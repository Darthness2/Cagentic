"""Pictures that are made here: the way from "there is no model yet" to one in the reply."""

from __future__ import annotations

import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_image_models import install, own_folders, posix  # noqa: E402, F401

from cagentic import image_files  # noqa: E402
from e2e.test_browser_smoke import app, page, send  # noqa: E402, F401

expect = sync_api.expect
Z, FLUX = image_files.MODELS


@posix
def test_from_no_model_to_a_picture_in_the_reply(app, page, monkeypatch):  # noqa: F811
    gw, _ = app
    pg, errors = page

    def arrives(model, room):
        gw.images.download.done = gw.images.download.total * 3 // 5 + 1
        for _ in range(20):
            gw.images.download.check()
            time.sleep(0.1)
        install(model)

    monkeypatch.setattr(gw.images, "_get", arrives)
    send(pg, "please draw a fox")
    pg.click(".picture-setup button")
    expect(pg.locator("#mbTabImages")).to_have_attribute("aria-selected", "true")
    card = pg.locator(f'.mb-pick[data-row="{Z.id}"]')
    # Cancelled, it is offered again as if nothing had been.
    card.get_by_role("button", name="Download").click()
    expect(card.locator('[role="progressbar"]')).to_have_attribute("aria-valuenow", "60")
    card.get_by_role("button", name="Cancel").click()
    card.get_by_role("button", name="Download").click()
    expect(card).to_contain_text("Installed", timeout=10000)
    expect(pg.locator("#mbToast")).to_contain_text("is ready")
    pg.click("#modelsClose")

    send(pg, "please draw a fox")
    shown = pg.locator(".made-picture img")
    expect(shown).to_be_visible(timeout=15000)
    expect(shown).to_have_attribute("alt", "A red fox in the snow")
    expect(pg.locator(".msg-body", has_text="Here is your fox.").last).to_be_visible()
    shown.click()
    expect(pg.locator("#pictureModal")).to_be_visible()
    pg.click("#pictureModal")
    # And it is there when the chat is opened again.
    pg.reload()
    expect(pg.locator(".made-picture img")).to_be_visible(timeout=15000)
    assert errors == []
