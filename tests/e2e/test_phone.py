"""The whole way of a phone: the switch on the computer, the code on the phone, a chat, and out."""

from __future__ import annotations

import threading

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import model_hub, tailnet  # noqa: E402

from .test_browser_smoke import send  # noqa: E402
from .test_settings_page import gw, pg, until  # noqa: E402, F401

HERE = "127.0.0.2"
PHONE = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 20_0 like Mac OS X) AppleWebKit/605.1.15 Mobile"


def enter(phone, code):
    """The page first tries without one, and shows the field after that."""
    phone.wait_for_selector("#code:visible")
    phone.locator("#code").press_sequentially(code)


def write(phone, text):
    """Return is a new line on a phone, so it is the button that sends."""
    phone.fill("#input", text)
    phone.tap("#send")
    phone.wait_for_function("state.busy||getThread().querySelector('.msg-row.assistant')")


def test_a_phone_pairs_chats_and_is_removed(gw, pg, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tailnet, "look", lambda: tailnet.Found(HERE, ("my-pc",)))
    monkeypatch.setattr(tailnet, "in_range", lambda address: address.startswith("127."))
    pg.evaluate("openSettings('devices')")
    assert not pg.is_visible("#stPairBtn")  # nothing could reach it yet
    pg.click("label.toggle:has(#setTailscale)")
    pg.wait_for_selector("#stPairBtn:visible")
    address = pg.text_content("#stTailAddress")
    assert address == f"http://{HERE}:{gw.port}"
    pg.click("#stPairBtn")
    pg.wait_for_selector("#stPair:not(.hidden)")
    code = pg.text_content("#stPairCode")

    context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
    phone = context.new_page()
    wrong = []
    phone.on("pageerror", lambda error: wrong.append(str(error)))
    phone.goto(address)
    phone.fill("#code", "000 000" if code != "000 000" else "111 111")
    phone.wait_for_selector("#said:has-text('isn’t right')")
    enter(phone, code)  # sent with the last digit
    phone.wait_for_selector("#input:enabled")
    until(lambda: phone.evaluate("state.bootReady"))

    # The computer says so by itself, and puts the used code away.
    pg.wait_for_selector("#stDevices:has-text('iPhone')")
    until(lambda: not pg.is_visible("#stPair"))

    assert phone.evaluate("document.documentElement.scrollWidth") <= 390
    write(phone, "hello from the phone")
    phone.wait_for_selector(".msg-row.assistant")
    phone.evaluate("openSettings('devices')")
    assert phone.is_disabled("#setTailscale") and not phone.is_visible("#stPairBtn")
    # Refused because only the computer may do it, which doesn't mean that the phone was removed.
    phone.evaluate("api('/api/accounts',{}).catch(()=>{})")
    phone.wait_for_timeout(500)
    assert not phone.is_visible("text=isn’t paired with your computer")
    # Signing in to a service opens a page on the computer, so a phone isn't offered what is refused.
    phone.evaluate("stSelectPane('connections')")
    phone.wait_for_selector("#svNote:has-text('on the computer itself')")
    phone.wait_for_selector(".sv-card:has-text('Notion')")
    assert phone.locator("#stPane-connections .sv-acts button:visible").count() == 0
    phone.reload()  # it stays signed in
    phone.wait_for_selector("#input:enabled")

    pg.click("#stDevices button")
    pg.click("#confirmOk")
    until(lambda: pg.locator("#stDevices button").count() == 0)
    phone.evaluate("api('/api/settings').catch(()=>{})")
    phone.wait_for_selector("text=isn’t paired with your computer", state="attached")
    phone.reload()
    phone.wait_for_selector("text=Pair this device")
    assert wrong == []
    context.close()


def test_nothing_lies_under_the_clock_or_the_bar_at_the_bottom(pg):  # noqa: F811
    """On a home screen the page is as high as the phone. The header and the sidebar lay under the
    clock there, because later rules undid the ones that made room for it."""
    context = pg.context.browser.new_context(**PHONE)
    phone = context.new_page()
    context.new_cdp_session(phone).send(
        "Emulation.setSafeAreaInsetsOverride", {"insets": {"top": 59, "bottom": 34}}
    )
    phone.goto(pg.url)
    phone.wait_for_selector("#input:enabled")
    until(lambda: phone.evaluate("state.bootReady"))
    write(phone, "hello")
    phone.wait_for_selector(".msg-row.assistant")

    def box(selector: str) -> tuple[float, float]:
        found = phone.locator(selector).first.bounding_box()
        return found["y"], found["y"] + found["height"]

    assert box("#logsBtn")[0] >= 59
    assert box(".msg-row.user")[0] >= box(".hud-header")[1]
    # That bar is 13 pixels high and the phone keeps 34 free for it. With all of them, and a margin of
    # its own, the message box stood far above the edge.
    assert 844 - 34 < box("#cmdBox")[1] <= 844 - 22
    phone.evaluate("openSettings('data')")
    phone.wait_for_timeout(300)
    assert box("#settingsModal .st-head")[0] >= 59
    phone.evaluate("$('#stBody').scrollTop=1e6")
    assert box("#stPane-data")[1] <= 844 - 34
    phone.evaluate("closeSettings(); openSessions()")
    phone.wait_for_timeout(400)
    assert box("#closeSessionsBtn")[0] >= 59 and box("#sessionsPanel .sidebar-foot")[1] <= 844 - 34
    context.close()


def test_switching_to_another_computer(gw, pg, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tailnet, "look", lambda: tailnet.Found(HERE, ("my-pc",)))
    monkeypatch.setattr(tailnet, "in_range", lambda address: address.startswith("127."))
    other = f"http://127.0.0.3:{gw.port}"
    monkeypatch.setattr(tailnet, "other_computers", lambda _p: [{"name": "MacBook", "url": other}])
    monkeypatch.setattr(gw, "this_computer", lambda: {"name": "Mete-PC", "system": "windows"})
    monkeypatch.setattr(gw, "advertised_name", lambda: "Mete-PC")
    pg.wait_for_timeout(200)
    assert not pg.is_visible("#computerBtn")  # the window of the app is about this computer
    gw.tailnet.open(wait=True)
    context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
    phone = context.new_page()
    phone.route(f"{other}/", lambda route: route.fulfill(body="the other one"))
    phone.goto(f"http://{HERE}:{gw.port}")
    enter(phone, gw.begin_pairing()["code"])
    phone.wait_for_selector("#input:enabled")
    phone.click("#logsBtn")
    phone.wait_for_selector("#computerBtn:has-text('Mete-PC')")
    phone.evaluate("closeSessions()")
    assert phone.inner_text("#msWhere") == "Mete-PC"  # in sight while a message is written
    phone.evaluate("showConfirm('It is removed from this computer.',()=>{})")
    assert phone.inner_text("#confirmMsg") == "It is removed from Mete-PC."
    phone.click("#confirmCancel")
    phone.click("#logsBtn")

    # One that went to sleep is still offered, and the list is there when this one sleeps too.
    monkeypatch.setattr(tailnet, "other_computers", lambda _p: [])
    gw._computers = (-60.0, [])
    phone.evaluate("loadComputers()")
    phone.click("#computerBtn")
    phone.wait_for_selector("#ctxMenu:has-text('not answering')")
    menu = phone.locator("#ctxMenu").bounding_box()
    assert menu["y"] >= 0 and menu["y"] + menu["height"] <= 844
    phone.route("**/api/bootstrap*", lambda route: route.abort())
    phone.keyboard.press("Escape")
    phone.evaluate("closeSessions(); reconcileCurrent()")
    phone.click(".note-act:has-text('Open MacBook')")
    phone.wait_for_url(f"{other}/")
    context.close()


@pytest.mark.parametrize("system, tab", [("windows", "For this PC"), ("mac", "For this Mac")])
def test_a_phone_says_what_the_computer_is_and_not_what_it_is(gw, pg, monkeypatch, system, tab):  # noqa: F811
    """Mete, Jan 2027: "My pc is selected but it says for this Mac". An iPhone took itself for one."""
    monkeypatch.setattr(tailnet, "look", lambda: tailnet.Found(HERE, ("my-pc",)))
    monkeypatch.setattr(tailnet, "in_range", lambda address: address.startswith("127."))
    monkeypatch.setattr(tailnet, "other_computers", lambda _p: [])
    monkeypatch.setattr(gw, "this_computer", lambda: {"name": "Study", "system": system})
    gw.tailnet.open(wait=True)
    context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
    context.add_init_script("Object.defineProperty(navigator,'platform',{get:()=>'iPhone'})")
    phone = context.new_page()
    # What was kept for this address before must not name the computer that answers there now.
    phone.add_init_script(
        'localStorage.setItem(\'cagentic_computers\',\'{"name":"Old","others":[]}\')'
    )
    phone.goto(f"http://{HERE}:{gw.port}")
    enter(phone, gw.begin_pairing()["code"])
    phone.wait_for_selector("#input:enabled")
    until(lambda: phone.evaluate("state.bootReady"))
    phone.evaluate("openModels()")
    assert phone.text_content("#mbTabRec") == tab
    assert phone.text_content("#modelsTitle") == "Models on Study"
    assert phone.evaluate("computerNow()") == "Study"
    context.close()


def test_thoughts_stay_the_way_they_were_left(pg):  # noqa: F811
    """Mete, Jan 2027: wants reasoning to stay folded or open after leaving and coming back."""
    send(pg, "quote the rules")
    pg.wait_for_selector(".think-box")
    until(lambda: not pg.evaluate("state.busy"))

    def opened() -> bool:
        return pg.evaluate("document.querySelector('.think-box').open")

    def come_back() -> None:
        pg.reload()
        pg.wait_for_selector(".think-box", state="attached")

    come_back()
    assert not opened()
    pg.click(".think-box > summary")
    come_back()
    assert opened() and pg.text_content(".think-body").strip()
    pg.click(".think-box > summary")
    come_back()
    assert not opened()
    # The search opens a box to show a match, which is nobody's choice.
    pg.evaluate("document.querySelector('.think-box').open=true")
    come_back()
    assert not opened()

    # Opened while it is still thinking, and left in the middle.
    send(pg, "ponder this")
    pg.click(".think-box.live > summary")
    pg.reload()
    pg.wait_for_selector(".think-box.live[open]")
    assert not opened()  # the first one
    pg.click("#stopBtn")  # it thinks for eight seconds, and the next test has no use for that


@pytest.fixture
def phone(pg):  # noqa: F811
    """The page as a phone has it. Its keyboard is a stand-in: `_keyboard(336)` covers that much."""
    context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
    context.add_init_script(
        "const seen=new EventTarget();"
        "Object.assign(seen,{height:innerHeight,width:innerWidth,scale:1,offsetTop:0});"
        "Object.defineProperty(window,'visualViewport',{value:seen});"
        "window._keyboard=h=>{ seen.height=innerHeight-h; seen.dispatchEvent(new Event('resize')); };"
    )
    page = context.new_page()
    wrong = []
    page.on("pageerror", lambda error: wrong.append(str(error)))
    page.goto(pg.url)
    page.wait_for_selector("#input:enabled")
    until(lambda: page.evaluate("state.bootReady"))
    yield page
    assert wrong == []
    context.close()


def test_writing_with_a_phones_keyboard(phone):
    phone.tap("#input")
    phone.keyboard.type("one")
    phone.keyboard.press("Enter")
    phone.keyboard.type("two")
    assert phone.input_value("#input") == "one\ntwo"
    # The page ends where the keyboard begins, with the top row still there.
    phone.evaluate("_keyboard(336)")
    until(lambda: phone.locator("#cmdBox").bounding_box()["y"] < 844 - 336)
    box = phone.locator("#cmdBox").bounding_box()
    assert 844 - 336 - 20 < box["y"] + box["height"] <= 844 - 336
    assert phone.locator(".hud-header").bounding_box()["y"] == 0
    phone.tap("#send")
    # It goes when the message does, and no reply brings it back.
    phone.wait_for_selector(".msg-row.assistant:not(.live) [data-act='copy']")
    until(lambda: not phone.evaluate("state.busy"))
    assert phone.evaluate("document.activeElement!==input")
    phone.evaluate("_keyboard(0)")
    until(lambda: phone.locator("#cmdBox").bounding_box()["y"] > 700)


def test_the_message_box_goes_down_with_the_keyboard(phone):
    """An iPhone doesn't always say that its keyboard has gone: the box stayed in mid-screen."""
    at_the_bottom = lambda: phone.locator("#cmdBox").bounding_box()["y"] > 700  # noqa: E731
    phone.tap("#input")
    phone.evaluate("_keyboard(336)")
    until(lambda: not at_the_bottom())
    phone.evaluate("input.blur()")
    until(at_the_bottom)
    # Told late, and wrongly: nobody is writing, so there is no keyboard.
    phone.evaluate("_keyboard(336)")
    phone.wait_for_timeout(200)
    assert at_the_bottom()
    # The height it knows is still the old one, so the next keyboard changes nothing it could tell.
    phone.tap("#input")
    until(lambda: not at_the_bottom())
    # Off to another app in the middle of writing. What was written stays.
    phone.keyboard.type("half a")
    phone.evaluate(
        "Object.defineProperty(document,'visibilityState',{value:'hidden',configurable:true});"
        "document.dispatchEvent(new Event('visibilitychange')); delete document.visibilityState"
    )
    until(at_the_bottom)
    assert phone.input_value("#input") == "half a"


def swipe(page, start, end, y=400, last="touchEnd"):
    client = page.context.new_cdp_session(page)
    say = lambda kind, points: client.send(  # noqa: E731
        "Input.dispatchTouchEvent", {"type": kind, "touchPoints": points}
    )
    say("touchStart", [{"x": start, "y": y}])
    for step in range(1, 9):
        say("touchMove", [{"x": start + (end - start) * step / 8, "y": y}])
    say(last, [])


def test_the_chats_come_and_go_with_the_finger(phone):
    is_open = "$('#sessionsPanel').classList.contains('open')"
    swipe(phone, 60, 330)
    until(lambda: phone.evaluate(is_open))
    until(lambda: phone.locator("#sessionsPanel").bounding_box()["x"] == 0)
    swipe(phone, 300, 30)
    until(lambda: not phone.evaluate(is_open))
    assert phone.evaluate("$('#backdrop').classList.contains('hidden')&&!$('#app').inert")


def test_going_to_another_app_leaves_the_chats_shut(phone):
    panel = phone.locator("#sessionsPanel")
    is_open = lambda: panel.evaluate("p=>p.classList.contains('open')")  # noqa: E731
    still = lambda: panel.evaluate(  # noqa: E731
        "p=>!p.classList.contains('dragged')&&!p.style.transform"
    )
    # Along the bottom, over the phone's own bar and the message box's buttons.
    for y in (838, 800):
        swipe(phone, 60, 330, y)
        assert not is_open() and still()
    # Higher up the phone takes the finger away: that is no swipe of ours.
    swipe(phone, 60, 330, last="touchCancel")
    assert not is_open() and still()
    swipe(phone, 60, 330)
    until(is_open)
    until(lambda: panel.bounding_box()["x"] == 0)
    swipe(phone, 300, 40, 838)
    swipe(phone, 300, 40, last="touchCancel")
    assert is_open() and still()


def test_settings_are_a_list_and_then_a_page(phone):
    phone.evaluate("openSettings()")
    assert phone.text_content("#stPaneTitle") == "Settings"
    assert not phone.is_visible("#stBody") and not phone.is_visible("#stTab-shortcuts")
    phone.tap("#stTab-appearance")
    assert phone.text_content("#stPaneTitle") == "Appearance"
    assert phone.is_visible("#stPane-appearance") and not phone.is_visible(".st-tabs")
    whole = {"x": 0, "y": 0, "width": 390, "height": 844}  # once it has opened, which grows it
    until(lambda: phone.locator(".st-card").bounding_box() == whole)
    phone.tap("#stBack")
    assert phone.is_visible("#stTab-appearance") and not phone.is_visible("#stBody")
    phone.tap("#closeSettings")
    phone.evaluate("openSettings('general')")  # asked for by name: the page itself
    assert phone.is_visible("#stPane-general") and not phone.is_visible("[data-pref='sendKey']")


def test_a_chat_at_the_size_of_a_phone(phone):
    for text in ("first", "second"):
        write(phone, text)
        until(lambda: not phone.evaluate("state.busy"))
    rows = phone.locator(".msg-row.user")
    until(lambda: rows.count() == 2)
    # Copy and edit stand under the last message, and come under another one with a tap on it.
    assert not rows.nth(0).locator("[data-act='edit']").is_visible()
    assert rows.nth(1).locator("[data-act='edit']").is_visible()
    rows.nth(0).locator(".bubble").tap()
    assert rows.nth(0).locator("[data-act='edit']").is_visible()
    # The answer begins at the left edge, where a column for the logo was.
    assert phone.locator(".msg-row.assistant .msg-body").first.bounding_box()["x"] <= 16
    # What was tapped doesn't stay lit: no rule for a mouse is left.
    left = """[...document.styleSheets].flatMap(s=>[...s.cssRules]).flatMap(r=>r.media?[...r.cssRules]:[r])
      .filter(r=>/^[^]*:hover/.test((r.selectorText||'').replace(/::-webkit.*/,''))).length"""
    assert phone.evaluate(left) == 0
    phone.tap("#newMissionBtn")
    until(lambda: phone.evaluate("$('#app').classList.contains('empty-chat')"))


def test_the_code_is_asked_for_once(gw, pg, monkeypatch):  # noqa: F811
    """Mete, Jan 2027: half an hour later the page asked for the code again."""
    monkeypatch.setattr(tailnet, "look", lambda: tailnet.Found(HERE, ("my-pc",)))
    monkeypatch.setattr(tailnet, "in_range", lambda address: address.startswith("127."))
    gw.tailnet.open(wait=True)
    address = f"http://{HERE}:{gw.port}"
    context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
    phone = context.new_page()
    phone.goto(address)
    enter(phone, gw.begin_pairing()["code"])
    phone.wait_for_selector("#input:enabled")
    context.clear_cookies()  # the key that the page keeps is enough
    phone.goto(address)
    phone.wait_for_selector("#input:enabled")
    context.close()

    # Another browser on the phone, or one that lost all of it: Tailscale says which phone it is.
    monkeypatch.setattr(tailnet, "phone_at", lambda _address: "phone")
    for code in (True, False):
        context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
        phone = context.new_page()
        phone.goto(address)
        if code:
            enter(phone, gw.begin_pairing()["code"])
        phone.wait_for_selector("#input:enabled")
        if code:
            context.close()

    for device in gw.list_devices()["devices"]:
        gw.remove_device({"id": device["id"]})
    phone.evaluate("sessionStorage.clear()")
    phone.goto(address)
    phone.wait_for_selector("#code:visible")
    context.close()


def test_a_phone_behind_tailscale_serve_comes_back_too(gw, pg, monkeypatch):  # noqa: F811
    """The real page, with the listener beside it: its policy has to let it ask there."""
    from test_phone_over_tailscale import _Serve

    from cagentic import gateway

    def called_from_the_phone(handler):
        handler.client_address = (HERE, 1)  # a browser on this computer has 127.0.0.1 there, too
        super(gateway._TicketHandler, handler).setup()

    monkeypatch.setattr(gateway._TicketHandler, "setup", called_from_the_phone, raising=False)
    monkeypatch.setattr(tailnet, "look", lambda: tailnet.Found(HERE, ("my-pc",)))
    monkeypatch.setattr(tailnet, "in_range", lambda a: a.startswith("127.") and a != "127.0.0.1")
    monkeypatch.setattr(tailnet, "phone_at", lambda a: "phone" if a == HERE else "")
    with _Serve((HERE, gw.port)) as serve:
        threading.Thread(target=serve.serve_forever, daemon=True).start()
        gw.tailnet.open(wait=True)
        assert gw.tailnet.ticket_address
        for code in (True, False):
            context = pg.context.browser.new_context(**PHONE, user_agent=AGENT)
            phone = context.new_page()
            phone.goto(f"http://{HERE}:{gw.port}")
            if code:
                enter(phone, gw.begin_pairing()["code"])
            phone.wait_for_selector("#input:enabled")
            context.close()
        serve.shutdown()


def test_models_open_without_the_keyboard(phone, monkeypatch):
    """Every page about models took the search box, and the keyboard came up over half of it."""
    monkeypatch.setattr(model_hub, "search_hf", lambda *a, **k: [])
    # Written down as it happens: a box that has the focus for a moment brings the keyboard too.
    phone.evaluate(
        "window._wrote=[]; document.addEventListener('focusin',e=>{"
        " if(e.target.matches('input,textarea')) _wrote.push(e.target.id); })"
    )
    wrote = lambda: phone.evaluate("_wrote.splice(0)")  # noqa: E731
    inside = lambda box: phone.evaluate("s=>$(s).contains(document.activeElement)", box)  # noqa: E731

    # The list under the model's name, also when somebody was writing: the keyboard goes then.
    phone.tap("#input")
    assert wrote() == ["input"]
    phone.tap("#modelSwitch")
    phone.wait_for_selector("#mmSearch:visible")
    assert wrote() == [] and inside("#modelMenu")
    phone.tap("#mmSearch")
    assert wrote() == ["mmSearch"]
    phone.keyboard.press("Escape")
    phone.wait_for_selector("#modelMenu", state="hidden")

    # The Models window, whichever page it opens on, and every way from one page to another.
    tabs = phone.eval_on_selector_all(".mb-tab", "all=>all.map(t=>t.dataset.tab)")
    assert {"recommended", "hf", "library", "installed"} <= set(tabs)
    for tab in tabs:
        phone.evaluate("tab=>openModels(tab)", tab)
        assert wrote() == [] and inside("#modelsModal"), tab
        for other in tabs:
            phone.tap(f".mb-tab[data-tab='{other}']")
            phone.wait_for_timeout(50)  # a frame or two: some of it is done later
            assert wrote() == [] and inside("#modelsModal"), (tab, other)
        phone.evaluate("closeModels()")
        phone.wait_for_timeout(50)
        assert wrote() == []

    # A tap on it still writes there, and so does emptying it in the middle of writing.
    phone.evaluate("openModels('library')")
    phone.tap("#mbSearch")
    phone.keyboard.type("qwen")
    assert phone.input_value("#mbSearch") == "qwen"
    phone.tap("#mbSearchClear")
    assert phone.input_value("#mbSearch") == ""
    assert phone.evaluate("document.activeElement.id") == "mbSearch"
