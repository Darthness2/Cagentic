"""How a reply is drawn in the terminal while it is being written.

It used to be coloured in pieces and left to the edge of the window: words were cut in two there
and went on at the very left, and tables, quotes, rules and code fences stood on the screen as
the model had typed them.
"""

from __future__ import annotations

import json
import os
import random
import re

import pytest

from cagentic import cli, ui
from cagentic.agent import Agent
from cagentic.terminal_markdown import text_width


@pytest.fixture
def window(monkeypatch):
    """Sets the size of a window without colours, and whether it is one or a file."""
    monkeypatch.setenv("NO_COLOR", "1")

    def resize(columns: int, lines: int = 24, terminal: bool = False) -> None:
        size = os.terminal_size((columns, lines))
        monkeypatch.setattr(ui.shutil, "get_terminal_size", lambda *_a: size)
        monkeypatch.setattr(ui, "supports_cursor_control", lambda *_a: terminal)

    resize(80)
    return resize


def streamed(text: str, chunks: int = 0, seed: int = 0, dim: bool = False) -> str:
    out: list[str] = []
    reply = ui.reply_stream(out.append)
    at, sizes = 0, random.Random(seed)
    while at < len(text):
        size = sizes.randint(1, chunks) if chunks else len(text)
        reply.feed(text[at : at + size], dim=dim)
        at += size
    reply.flush()
    return "".join(out)


def on_screen(written: str) -> list[str]:
    """What a terminal shows after all of it: this knows the way up and how to clear a line."""
    lines, row = [""], 0
    for part in re.findall(r"\x1b\[\d*[A-Za-z]|\n|\r|[^\x1b\n\r]+", written):
        if part == "\n":
            row += 1
            lines += [""] * (row - len(lines) + 1)
        elif part == "\r":
            lines[row] = lines[row]  # what comes next clears the line first
        elif part == "\x1b[2K":
            lines[row] = ""
        elif part.endswith("A"):
            row -= int(part[2:-1])
        else:
            lines[row] += part
    while lines and not lines[-1]:
        lines.pop()
    return lines


def test_words_go_to_the_next_line_whole_and_below_their_text(window):
    window(44)
    assert streamed(
        "A paragraph that is longer than the window is wide.\n\n"
        "1. An item that goes on and on for more than a line\n"
        "   - with one below it, which is long as well\n"
        "2. Two\n"
    ) == (
        "  ● A paragraph that is longer than the\n"
        "    window is wide.\n"
        "\n"
        "    1. An item that goes on and on for more\n"
        "       than a line\n"
        "       • with one below it, which is long as\n"
        "         well\n"
        "    2. Two"
    )


def test_quotes_rules_tasks_and_code_are_drawn_not_typed(window):
    window(30)
    assert streamed(
        "> Said by someone who has a lot to say.\n\n---\n\n"
        "- [ ] open\n- [x] done\n\n```py\nif x:\n\treturn 'a line that is too long'\n```\nEnd."
    ) == (
        "  ● │ Said by someone who has\n"
        "    │ a lot to say.\n"
        "\n"
        "    ──────────────────────────\n"
        "\n"
        "    [ ] open\n"
        "    [x] done\n"
        "\n"
        "    │ if x:\n"
        "    │     return 'a line that \n"
        "    │ is too long'\n"
        "    End."
    )


TABLE = (
    "Prices:\n\n| Name | What it does | Cost |\n|---|:-:|--:|\n"
    "| Alpha | small | 1 |\n| B | **much** longer than the first | 22 |\n"
    "| Gamma | `a|b` | 333 |\n\nThat is all.\n"
)


def test_a_table_has_columns(window):
    assert streamed(TABLE).split("\n") == [
        "  ● Prices:",
        "",
        "    Name  │        What it does        │ Cost",
        "    ──────┼────────────────────────────┼─────",
        "    Alpha │           small            │    1",
        "    B     │ much longer than the first │   22",
        "    Gamma │            a|b             │  333",
        "",
        "    That is all.",
    ]


@pytest.mark.parametrize("columns", [24, 40, 80])
def test_a_table_that_grows_is_drawn_again_in_its_place(window, columns):
    window(columns)
    finished = streamed(TABLE).split("\n")
    window(columns, terminal=True)
    live = streamed(TABLE, chunks=5, seed=columns)
    assert "\x1b[" in live, "each row is shown when it is written, not all at the end"
    assert on_screen(live) == [line.rstrip() for line in finished]


def test_a_table_taller_than_the_window_never_draws_above_it(window):
    rows = "".join(f"| {n} | {'x' * n} |\n" for n in range(1, 40))
    window(80, lines=14, terminal=True)
    live = streamed("| n | x |\n|--|--|\n" + rows)
    assert max(int(up or 1) for up in re.findall(r"\x1b\[(\d*)A", live)) < 10
    shown = "\n".join(on_screen(live))
    assert all(f"{n} " in shown and "x" * n in shown for n in range(1, 40))


def test_a_long_address_stays_in_one_piece_where_the_terminal_can_go_on_with_it(window):
    address = "https://example.test/" + "a-long-path/" * 6
    window(40, terminal=True)
    assert address in streamed(f"Look at {address} now")
    window(40)  # a file has no edge to go around
    assert all(text_width(line) <= 40 for line in streamed(f"Look at {address} now").split("\n"))


def test_names_paths_prices_and_sums_are_not_markup(window):
    text = r"Set __init__ or snake_case_name in C:\Users\_me_\*.py, 2 * 3 * 4 is $5 to $10."
    assert streamed(text).replace("\n    ", " ") == "  ● " + text


# Pieces of what models write, whole and broken.
_WRITTEN = """**bold**|*it*|`code x`|``a`b``|[a link](http://x.y/z_(1)_)|a_b_c|~~s t~~|***b i***|$5
\\(x^2\\)|$a_1$|C:\\Users\\_a_|https://a.b/c_d.|&lt;|<br>|中文字。|é|**|*|`|_|[|]|(|)|- |1. |> |#|```
<step 1/3>|\t|  |İstanbul|a-word-that-is-too-long-for-the-window-it-is-in|~~~|\\[|$$|word|word|word"""


def test_what_is_shown_never_depends_on_how_the_text_arrived(window):
    window(36)
    pick = random.Random(7)
    parts = re.split(r"[|\n]", _WRITTEN) + ["| a | b |", "|---|---|", "|"]
    starts = ["", "", "", "- ", "1. ", "  - ", "> ", "## ", "```py", "```", "| ", "| a | b |"]
    for number in range(250):
        text = "\n".join(
            pick.choice(starts)
            + pick.choice(["", " "]).join(pick.choice(parts) for _ in range(pick.randint(0, 7)))
            for _ in range(pick.randint(1, 9))
        )
        whole = streamed(text)
        assert all(text_width(line) <= 36 for line in whole.split("\n")), text
        for size in (1, 7, 30):
            assert streamed(text, chunks=size, seed=number) == whole, text


def test_vowel_signs_that_stand_above_a_letter_take_no_column():
    assert text_width("ที่นี่") == 2  # Thai: two letters, each with signs above it
    assert text_width("हिन्दी") == 5  # the signs beside a letter have a column of their own
    assert text_width("日本 é") == 6


def test_reasoning_wraps_and_keeps_its_own_lines(window):
    window(30)
    text = "The person asks for **two** things, so:\n  1. look it up\n\n  2. answer"
    expected = (
        "  · The person asks for\n    **two** things, so:\n      1. look it up\n\n      2. answer"
    )
    assert streamed(text, dim=True) == expected
    assert streamed(text, chunks=3, dim=True) == expected


def test_a_control_sequence_cut_in_two_does_not_reach_the_screen(window):
    out: list[str] = []
    reply = ui.reply_stream(out.append)
    for piece in ("red \x1b", "[31", "mtext \x1b]0;ti", "tle\x07end\x1b"):
        reply.feed(piece)
    reply.flush()
    assert "".join(out) == "  ● red text end"


def test_an_earlier_answer_looks_like_it_did_live(window, capsys):
    ui.assistant(TABLE)
    assert capsys.readouterr().out == streamed(TABLE) + "\n"
    cli._replay_conversation(
        [
            {"role": "user", "content": "do it", "_id": "a"},
            {"role": "assistant", "content": "<plan>Look\nWrite</plan>\nOn it."},
        ]
    )
    shown = capsys.readouterr().out
    assert "<plan>" not in shown and "2  Write" in shown and "● On it." in shown


_CHART = {"title": "Visitors", "labels": ["Mon", "Tue"], "values": [1200, 600]}


def test_a_chart_in_an_answer_is_drawn(window):
    """The app draws it. Here it was the JSON it is written in."""
    window(60)
    text = f"Here:\n\n```hud\n{json.dumps({'panel': 'bar', **_CHART})}\n```\n\nThat is all."
    whole = streamed(text)
    assert "panel" not in whole and "Visitors" in whole and whole.endswith("That is all.")
    monday, tuesday = (line for line in whole.split("\n") if "█" in line)
    assert "1,200" in monday and monday.count("█") == 2 * tuesday.count("█")
    for size in (1, 7, 30):
        assert streamed(text, chunks=size) == whole
    # What can't be read stands there as it was written, also when the answer ends in the middle.
    for end in ("", "\n```\nAnd on."):
        assert '{"panel": "bar", "labels": [' in streamed(
            '```hud\n{"panel": "bar", "labels": [' + end
        )


def test_a_card_marked_as_json_is_a_card_and_other_json_is_code(window):
    """Muse Glimmer wrote its cards that way, and they stood there as a line of JSON."""
    window(60)
    card = '{"panel": "list", "title": "At a glance", "items": ["AnyGear", "Desktop"]}'
    for tag in ("json", ""):
        text = f"Here:\n\n```{tag}\n{card}\n```\n\nThat is all."
        whole = streamed(text)
        assert "panel" not in whole and "AnyGear" in whole and whole.endswith("That is all.")
        for size in (1, 7, 30):
            assert streamed(text, chunks=size) == whole
        for code in ('{"panel": "grafana"}', '{"panel', "[1, 2]", ""):
            text = f"Here:\n\n```{tag}\n{code}\n```\n\nThat is all."
            whole = streamed(text)
            assert code in whole and whole.endswith("That is all.")
            assert streamed(text, chunks=1) == whole


def test_a_step_that_shows_a_chart_shows_it(window, tmp_path, monkeypatch, capsys):
    """Its line said "Showed a card", and there was none."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    asked: list[dict] = []

    class Client:
        supports_streaming, host, num_ctx = False, "http://unused", 8192

        def chat(self, *_args, **kwargs) -> dict:
            asked.append(kwargs["messages"][-1])
            if asked[-1]["role"] == "tool":
                return {"role": "assistant", "content": "There."}
            call = {"name": "show_widget", "arguments": {"type": "bar chart", **_CHART}}
            return {"role": "assistant", "content": "", "tool_calls": [{"function": call}]}

    agent = Agent(Client(), "test-model", tmp_path, stream=False)
    agent.turn("Draw it")
    shown = capsys.readouterr().out
    assert "Visitors" in shown and shown.count("█") == 36
    assert asked[-1]["content"] == "OK: displayed bar widget 'Visitors'"
    agent.answer_apart = True  # `cagentic -p … > file`: there it isn't seen, so the words have it
    agent.turn("Draw it again")
    assert "█" not in capsys.readouterr().out
    assert "Put this into your answer" in asked[-1]["content"] and "1200" in asked[-1]["content"]
