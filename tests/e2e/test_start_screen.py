"""The desktop app's first screen in a real browser, driven the way desktop.py drives it.

It is a file on disk, not a page of the gateway: it is there before the gateway is. Python calls
`cagenticSplash.show(state)`, and its buttons call back through `pywebview.api`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import desktop  # noqa: E402

BRIDGE = """() => {
  window.called = [];
  const api = {}; for (const name of ['retry', 'get_ollama', 'open_logs', 'skip_setup'])
    api[name] = () => { window.called.push(name); };
  window.pywebview = { api }; window.dispatchEvent(new Event('pywebviewready'));
}"""


@pytest.fixture()
def splash():
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)
        page = browser.new_page(viewport={"width": 760, "height": 520})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(desktop.splash_page_url("dark"))
        page.evaluate(BRIDGE)
        yield page
        browser.close()
        assert errors == []


def show(page, view: str, **fields) -> list[str]:
    """The screen as desktop.py puts it up, and the buttons on it."""
    page.evaluate("s => cagenticSplash.show(s)", {"view": view, **fields})
    page.wait_for_timeout(450)  # it fades in
    return page.locator("button:visible").all_inner_texts()


def test_each_problem_offers_what_helps_with_it(splash) -> None:
    """ "Download Ollama" was the answer to all three: also when Ollama was installed but asleep, and
    when it runs on another computer that didn't answer."""
    assert show(splash, "ollama") == ["Get Ollama", "Use ChatGPT or Claude instead"]
    away = {"title": "Can't reach Ollama", "detail": "It isn't answering."}
    assert show(splash, "ollama", **away) == ["Try again", "Open Cagentic anyway"]
    # And back: a screen puts its own words back, not what the last one said.
    assert show(splash, "ollama") == ["Get Ollama", "Use ChatGPT or Claude instead"]
    assert splash.inner_text("#ollamaTitle") == "First, get Ollama"
    assert show(splash, "error", detail="[WinError 10048] in use") == [
        "Try again",
        "Open log folder",
    ]
    assert splash.inner_text("#errorDetail") == "[WinError 10048] in use"

    show(splash, "ollama")
    splash.click("button:has-text('Get Ollama')")
    assert "open in your browser" in splash.inner_text("#ollamaHint")
    splash.click("button:has-text('Use ChatGPT')")
    assert splash.evaluate("called") == ["get_ollama", "skip_setup"]
    assert splash.is_visible("text=Opening Cagentic")


def test_a_way_in_that_the_app_does_not_have_is_not_offered(splash) -> None:
    splash.evaluate("() => { delete window.pywebview.api.skip_setup; }")
    assert show(splash, "ollama") == ["Get Ollama"]


def test_the_ring_stays_where_it_is_and_everything_fits(splash) -> None:
    """Everything was centred, so the ring jumped up with each line that came under it."""
    states: list[tuple[str, dict]] = [
        ("starting", {"status": "Looking for Ollama…"}),
        ("ollama", {}),
        ("ollama", {"title": "Ollama didn't start", "detail": "It is installed. " * 9}),
        ("error", {"detail": "Traceback (most recent call last):\n" * 12}),
    ]
    tops = set()
    for view, fields in states:
        show(splash, view, **fields)
        tops.add(round(splash.locator(".mark").bounding_box()["y"]))
        for button in splash.locator("button:visible").all():
            box = button.bounding_box()
            assert box["y"] + box["height"] <= 520, (view, fields)
        assert not splash.is_visible("#version"), "it lay across the buttons in a low window"
    assert len(tops) == 1
