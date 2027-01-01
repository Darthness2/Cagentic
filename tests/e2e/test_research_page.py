"""Deep research from the button in the message box to a report whose numbers lead to its sources."""

from __future__ import annotations

import os
import time

from cagentic import web

from .test_composer import app, busy, page, until  # noqa: F401

SITES = {
    "https://lakes.example/report": "Lake Mead fell to 1,056 feet in November 2026. " * 8,
    "https://water.example/news": "The lake holds 31 percent of what it can. " * 8,
}


def shot(pg, name: str) -> None:
    if folder := os.environ.get("CAGENTIC_SHOTS"):
        pg.screenshot(path=f"{folder}/{name}.png")


def test_a_question_becomes_a_report_with_sources(app, page, monkeypatch):  # noqa: F811
    gw, _ = app
    hits = [web.Hit(u.split("/")[2], u, "", "2026-12-01") for u in SITES]
    monkeypatch.setattr(web, "find", lambda *a, **k: web.Found(hits, "Bing", ""))

    def article(url, verify=True):
        time.sleep(0.6)
        return f"{url.split('/')[2]} on the lake", "2026-12-01", SITES[url]

    monkeypatch.setattr(web, "article", article)
    gw.agent.client.reply = (
        "**Lake Mead is very low**, at 1,056 feet [1].\n\n## How full it is\n\n"
        "It holds 31 percent of what it can [2]. Nobody knows more [7]."
    )
    button = page.locator("#researchBtn")
    page.fill("#input", "How low is Lake Mead?")
    button.click()
    assert page.input_value("#input") == "/research How low is Lake Mead?"
    assert button.get_attribute("aria-pressed") == "true"
    shot(page, "1-composer")
    button.click()
    assert page.input_value("#input") == "How low is Lake Mead?"
    assert button.get_attribute("aria-pressed") == "false"
    button.click()
    page.keyboard.press("Enter")
    page.wait_for_selector(".user-tag")
    assert button.get_attribute("aria-pressed") == "false"
    until(lambda: "reading" in page.inner_text("#log") or "of 2" in page.inner_text("#log"))
    shot(page, "2-working")

    assert until(lambda: "Sources" in page.inner_text("#log") and not busy(page))

    def check() -> None:
        assert page.inner_text(".msg-row.user .user-message-text") == "How low is Lake Mead?"
        assert "2 pages read" in page.inner_text("#log")
        assert "[7]" not in page.inner_text("#log")
        links = page.locator("#log a[href='https://lakes.example/report']")
        assert links.count() >= 2  # the number in the text, and the list

    check()
    shot(page, "3-report")
    page.reload()
    page.wait_for_selector(".user-tag")
    check()


def test_the_search_service_is_chosen_under_web(app, page, monkeypatch):  # noqa: F811
    monkeypatch.setattr("cagentic.search_services.check", lambda found, verify=True: "")
    page.evaluate("openSettings('tools')")
    page.select_option("#setSearch", "tavily")
    page.fill("#setSearchKey", "tvly-0123456789abcdef")
    shot(page, "4-key")
    page.keyboard.press("Enter")
    page.wait_for_selector("#needs-web .st-dot.on")
    assert "Tavily works." in page.inner_text("#needs-web")
    assert "0123456789" not in page.content()
    shot(page, "5-works")


def test_it_fits_a_phone(app, page):  # noqa: F811
    page.set_viewport_size({"width": 360, "height": 740})
    page.click("#researchBtn")
    page.keyboard.type("How low is Lake Mead?")
    assert page.input_value("#input") == "/research How low is Lake Mead?"
    shot(page, "6-phone")
    box = page.locator("#input").bounding_box()
    assert box and box["width"] > 120
    assert page.evaluate("document.documentElement.scrollWidth") <= 360
