"""The whole way of a phone: the switch on the computer, the code on the phone, a chat, and out."""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import tailnet  # noqa: E402

from .test_browser_smoke import send  # noqa: E402
from .test_settings_page import gw, pg, until  # noqa: E402, F401

HERE = "127.0.0.2"
PHONE = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 20_0 like Mac OS X) AppleWebKit/605.1.15 Mobile"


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
    phone.locator("#code").press_sequentially(code)  # sent with the last digit
    phone.wait_for_selector("#input:enabled")
    until(lambda: phone.evaluate("state.bootReady"))

    # The computer says so by itself, and puts the used code away.
    pg.wait_for_selector("#stDevices:has-text('iPhone')")
    until(lambda: not pg.is_visible("#stPair"))

    assert phone.evaluate("document.documentElement.scrollWidth") <= 390
    send(phone, "hello from the phone")
    phone.wait_for_selector(".msg-row.assistant")
    phone.evaluate("openSettings('devices')")
    assert phone.is_disabled("#setTailscale") and not phone.is_visible("#stPairBtn")
    # Refused because only the computer may do it, which doesn't mean that the phone was removed.
    phone.evaluate("api('/api/accounts',{}).catch(()=>{})")
    phone.wait_for_timeout(500)
    assert not phone.is_visible("text=isn’t paired with your computer")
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
    send(phone, "hello")
    phone.wait_for_selector(".msg-row.assistant")

    def box(selector: str) -> tuple[float, float]:
        found = phone.locator(selector).first.bounding_box()
        return found["y"], found["y"] + found["height"]

    assert box("#logsBtn")[0] >= 59
    assert box(".msg-row.user")[0] >= box(".hud-header")[1]
    assert box("#cmdBox")[1] <= 844 - 34
    phone.evaluate("openSettings('data')")
    phone.wait_for_timeout(300)
    top, bottom = box("#settingsModal .modal-card")
    assert top >= 59 and bottom <= 844 - 34
    phone.evaluate("closeSettings(); openSessions()")
    phone.wait_for_timeout(400)
    assert box("#closeSessionsBtn")[0] >= 59 and box("#sessionsPanel .sidebar-foot")[1] <= 844 - 34
    context.close()
