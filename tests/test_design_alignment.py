"""One product across its surfaces.

The gateway's web page and the browser extension (and, before it was shelved off main, the iOS
app) are separate codebases that a user experiences as one thing. They already shared a palette and a spacing scale; what made them read
as different products was the type — the app was set in Space Grotesk and Plus Jakarta Sans while
both browser surfaces were on system-UI and Inter.

These pin the parts that are easy to change on one surface and forget on the others. Where the two
disagreed, the app is the reference.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "cagentic" / "gateway_assets"
EXTENSION = ROOT / "extension"

WEB_CSS = (WEB / "app.css").read_text(encoding="utf-8")
EXTENSION_CSS = (EXTENSION / "theme.css").read_text(encoding="utf-8")

# One family in two cuts since the black and white rebrand: Geist for everything that is read
# (chrome and conversation alike), Geist Mono for code. The `--reading` token survives so the
# conversation can be retuned on its own, but it names the same face as the chrome.
UI_FACE = "Geist"
READING_FACE = "Geist"
CODE_FACE = "Geist Mono"

FONT_FILES = (
    "Geist-Regular",
    "Geist-Medium",
    "Geist-SemiBold",
    "Geist-Bold",
    "Geist-Italic",
    "GeistMono-Regular",
    "GeistMono-Medium",
)


def test_every_surface_names_the_same_faces() -> None:
    for name, source in (
        ("web", WEB_CSS),
        ("extension", EXTENSION_CSS),
    ):
        for face in (UI_FACE, READING_FACE, CODE_FACE):
            assert face in source, f"{name} does not use {face}"


def test_both_browser_surfaces_ship_the_faces_they_name() -> None:
    # A @font-face pointing at a file that is not there falls back silently to system type, which
    # is exactly the divergence this is here to prevent — and it looks fine on the machine that
    # has the fonts installed locally.
    for directory in (WEB / "fonts", EXTENSION / "fonts"):
        present = {path.stem for path in directory.glob("*.woff2")}
        assert set(FONT_FILES) <= present, f"{directory} is missing {set(FONT_FILES) - present}"


def test_the_web_splits_type_by_role() -> None:
    # Chrome, conversation and payloads each keep their own token even though the first two now
    # name the same family — the split is what lets the conversation be retuned without the chrome.
    assert "--reading:" in WEB_CSS
    body = re.search(r"^\.msg-body \{[^}]*\}", WEB_CSS, re.M).group(0)
    assert "font-family: var(--reading)" in body
    assert '--code: "Geist Mono"' in WEB_CSS


def test_the_reading_size_is_set_for_geist() -> None:
    # 16px body and 14px code. The 17/16 pair was the iOS app's text styles, matched while that app
    # was the reference; Geist runs wider than Plus Jakarta Sans and Geist Mono wider than
    # JetBrains Mono, so the same numbers read a size too large.
    assert "--fs-base: 16px;" in WEB_CSS
    assert "--fs-code: 14px;" in WEB_CSS


def test_the_shared_geometry_has_not_drifted() -> None:
    def declares(css: str, token: str, value: str) -> bool:
        # The stylesheets pad token values into columns, so match on the declaration not the text.
        return re.search(rf"{re.escape(token)}:\s*{re.escape(value)}\s*;", css) is not None

    for token, value in (("--r-control", "6px"), ("--r-card", "10px"), ("--r-sheet", "10px")):
        assert declares(WEB_CSS, token, value), token
        assert declares(EXTENSION_CSS, f"--cag-r-{token.removeprefix('--r-')}", value), token
    # The app's Spacing scale, in the same order.
    for index, value in enumerate(("4px", "8px", "12px", "16px", "24px", "32px", "48px"), start=1):
        assert declares(WEB_CSS, f"--s-{index}", value), f"--s-{index}"
