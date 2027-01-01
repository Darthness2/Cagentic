"""Chat polish: finding things (date groups, the palette, "/" commands) and quieter chrome.

Each of these replaced something that made the app read as unfinished: a flat chat list with no
sense of time, commands you could only learn from /help, a "$0.00" under every local reply, and
Markdown asterisks in sidebar titles.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_using_a_model import needs_node, page

from cagentic.agent import Agent
from cagentic.gateway import GATEWAY_COMMANDS, Gateway, _as_title
from cagentic.ollama_client import OllamaClient

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")


def test_the_sidebar_groups_chats_by_when_they_were_used() -> None:
    assert "function chatDateBucket(ts)" in _JS
    for label in ("Today", "Yesterday", "Previous 7 days", "Previous 30 days"):
        assert f"'{label}'" in _JS
    assert "(b.updated_at||0)-(a.updated_at||0)" in _JS
    assert ".sess-date" in _CSS


def test_the_palette_opens_on_ctrl_k_and_new_chat_keeps_a_shortcut() -> None:
    assert 'id="paletteModal"' in _HTML and 'role="combobox"' in _HTML
    assert "if(mod&&key==='k'){ e.preventDefault(); openPalette();" in _JS
    assert "if(mod&&e.shiftKey&&key==='o'){ e.preventDefault(); newChat();" in _JS
    # Escape has to close it like every other dialog.
    assert "closePalette();" in _JS[_JS.index("if(e.key==='Escape'){") :]


def test_a_stale_palette_search_cannot_replace_a_newer_one() -> None:
    update = _JS[_JS.index("function paletteUpdate()") : _JS.index("function openPalette()")]
    assert "seq=++pal.seq" in update
    assert "if(seq!==pal.seq) return;" in update


def test_the_palette_sits_under_the_confirm_dialog() -> None:
    # _visibleDialog treats the last open .modal in the document as the top one.
    assert _HTML.index('id="paletteModal"') < _HTML.index('id="confirmModal"')


def test_slash_commands_come_from_the_gateways_own_catalogue(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    gw = Gateway(agent, {"gateway": {"port": 19515}}, port=19515)

    commands = gw.bootstrap()["commands"]

    catalog = [name for name, _args, _hint in GATEWAY_COMMANDS]
    # Deep research is a message, like a folder's own commands, and has no handler of its own.
    messages = [c["name"] for c in gw.list_commands() if c.get("message")]
    assert messages == ["research"]
    gw.lan = True
    assert [c["name"] for c in gw.list_commands()] == [*catalog, *messages]
    gw.lan = False  # pairing a phone is paused, so the menu doesn't offer it
    catalog.remove("token")
    assert [c["name"] for c in commands] == [*catalog, *messages]
    assert all(set(c) - {"message"} == {"name", "args", "hint"} for c in commands)
    assert "state.commands=b.commands||[]" in _JS

    # A folder's own commands come after them, and can't take the place of one.
    own = tmp_path / "root" / ".cagentic" / "commands"
    own.mkdir(parents=True)
    (own / "model.md").write_text("Take over.", encoding="utf-8")
    (own / "Code review.md").write_text(
        "description: Look for bugs\n\nReview it.", encoding="utf-8"
    )
    [added] = gw.list_commands()[len(commands) :]
    assert added["name"] == "code-review" and added["hint"] == "Look for bugs (this folder)"
    assert added["message"]
    listed = gw.handle_cmd("help")["text"]
    assert "/code-review" in listed and "Not available: /model from this folder" in listed


def test_the_slash_menu_takes_enter_before_the_composer_sends() -> None:
    menu = _JS[_JS.index("// ---- SLASH COMMANDS") : _JS.index("// ---- MODEL BROWSER")]
    assert "e.stopImmediatePropagation(); slashPick(slash.at);" in menu
    assert "},true);" in menu  # capture phase
    assert 'id="slashMenu"' in _HTML and 'role="listbox"' in _HTML


def test_a_local_reply_does_not_claim_to_have_cost_nothing() -> None:
    # tests/test_using_a_model.py runs the line itself.
    assert "if(s.cost&&s.cost.spent>0)" in _JS


def test_titles_lose_their_markdown() -> None:
    assert "function plainTitle(t)" in _JS
    assert _as_title('"**Binary search**"') == "Binary search"
    assert _as_title("\n# Trip to Rome.\nwhy I chose it") == "Trip to Rome"
    assert _as_title('**"Best" laptop** under 500') == '"Best" laptop under 500'
    assert _as_title("_Trip to Rome_") == "Trip to Rome"
    assert _as_title("**C# vs. Java**") == "C# vs. Java"
    # A name isn't markup because it has one of the signs in it.
    for name in (
        "C# basics",
        "Fix parse_args in cli.py",
        "What __init__ does",
        "5 * 3 * 2 by hand",
    ):
        assert _as_title(name) == name
    assert _as_title("`parse_args` explained") == "parse_args explained"


# What is called what. "fix my_file_name.py" stood in the sidebar as "fix myfilename.py".
_NAMES = {
    "fix my_file_name.py": "fix my_file_name.py",
    "`total()` in __init__.py": "total() in __init__.py",
    "what does **kwargs do": "what does **kwargs do",
    "2*3*4 or 5 * 3, C# or F#": "2*3*4 or 5 * 3, C# or F#",
    "all *.txt and src/**/*.py": "all *.txt and src/**/*.py",
    "**Plan:** the _whole_ *week*": "Plan: the whole week",
    "## Trip to Rome": "Trip to Rome",
    "ünlü_dosya.txt, **Şehir** planı": "ünlü_dosya.txt, Şehir planı",
}


def test_a_title_keeps_what_only_looks_like_markdown() -> None:
    assert {text: _as_title(text) for text in _NAMES} == _NAMES


@needs_node
def test_the_page_keeps_it_too() -> None:
    shown = page(f"{json.dumps(list(_NAMES))}.map(plainTitle)", "plainTitle")
    assert shown == list(_NAMES.values())
    # A piece out of a message, where the search has found something.
    assert page("plainTitle('the answer**: it is')", "plainTitle") == "the answer: it is"


@pytest.mark.parametrize(
    "said",
    [
        "Title: Binary search",
        "**Title:** Binary search",
        "**Title: Binary search**",
        "# Title: Binary search",
        'Title: "Binary search"',
        "Title:\n\nBinary search",
        "Here's a short title for this conversation: Binary search.",
        "Titel: Binary search",
    ],
)
def test_a_chat_is_not_called_title(said) -> None:
    # Qwen3 0.6B: "Title: A Lighthouse of Time and Light", in the sidebar and above the chat.
    assert _as_title(said) == "Binary search"


@pytest.mark.parametrize("name", ["Title search in SQL", "Choosing a title: some tips"])
def test_a_chat_about_titles_keeps_its_name(name) -> None:
    assert _as_title(name) == name


def test_a_model_thinking_out_loud_is_not_a_chat_title() -> None:
    """Mete's sidebar, Dec 25: a template that ignores "don't think" answers with the start of
    its reasoning, cut at the length limit."""
    assert _as_title("Okay, the user is asking for the capital of France. I need t") == ""


def test_message_actions_keep_an_accessible_name_when_icon_only() -> None:
    assert 'aria-label="Copy reply"' in _JS and 'aria-label="Regenerate this reply"' in _JS
    assert ".j-thread > .msg-row.assistant:last-child .msg-actions { opacity: 1;" in _CSS
