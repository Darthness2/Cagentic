"""A model's own way to call a tool, where nothing has made a call of it on the way.

Of a model file from Hugging Face, Ollama often knows neither how it writes a call nor how it marks
its thoughts. The person read "<function=read_file> <parameter=path>" as the answer, and nothing
had been done.
"""

from __future__ import annotations

import random
import re

import pytest

from cagentic import written_calls
from cagentic.calls_in_words import find
from cagentic.engine import _Markup, _until_turn_mark
from cagentic.gateway import Gateway

NOTES = {"path": "notes.txt"}
BAR, SEP = "\uff5c", "\u2581"

# How it is written -> what it calls.
WRITTEN = {
    "hermes": (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "notes.txt"}}\n</tool_call>',
        NOTES,
    ),
    "hermes, never closed": (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "notes.txt"}}',
        NOTES,
    ),
    "arguments as text": (
        '<tool>{"name": "read_file", "arguments": "{\\"path\\": \\"notes.txt\\"}"}</tool>',
        NOTES,
    ),
    "qwen 3.5": (
        "<tool_call>\n<function=read_file>\n<parameter=path>\nnotes.txt\n</parameter>\n"
        "<parameter=start_line>\n2\n</parameter>\n</function>\n</tool_call>",
        {**NOTES, "start_line": "2"},
    ),
    "qwen coder, which forgets how it begins": (
        "<function=read_file>\n<parameter=path>\nnotes.txt\n</parameter>\n</function>\n</tool_call>",
        NOTES,
    ),
    "llama": ('<function=read_file>{"path": "notes.txt"}</function>', NOTES),
    "llama's other way": (
        '<|python_tag|>{"name": "read_file", "parameters": {"path": "notes.txt"}}',
        NOTES,
    ),
    "glm": (
        "<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>notes.txt</arg_value>\n</tool_call>",
        NOTES,
    ),
    "gemma 4": (
        '<|tool_call>call:read_file{path:<|"|>notes.txt<|"|>,start_line:2}<tool_call|>',
        {**NOTES, "start_line": 2},
    ),
    "lfm": ('<|tool_call_start|>[read_file(path="notes.txt")]<|tool_call_end|>', NOTES),
    "mistral": ('[TOOL_CALLS]read_file[ARGS]{"path": "notes.txt"}', NOTES),
    "older mistral": (
        '[TOOL_CALLS] [{"name": "read_file", "arguments": {"path": "notes.txt"}}]',
        NOTES,
    ),
    "granite": ('<|tool_call|>[{"name": "read_file", "arguments": {"path": "notes.txt"}}]', NOTES),
    "minimax": (
        '<minimax:tool_call>\n<invoke name="read_file">\n<parameter name="path">notes.txt'
        "</parameter>\n</invoke>\n</minimax:tool_call>",
        NOTES,
    ),
    "deepseek": (
        f"<{BAR}tool{SEP}calls{SEP}begin{BAR}><{BAR}tool{SEP}call{SEP}begin{BAR}>function"
        f'<{BAR}tool{SEP}sep{BAR}>read_file\n```json\n{{"path": "notes.txt"}}\n```'
        f"<{BAR}tool{SEP}call{SEP}end{BAR}><{BAR}tool{SEP}calls{SEP}end{BAR}>",
        NOTES,
    ),
}


def _shown(text: str, native: bool, size: int) -> str:
    """What a person reads of it when it comes in pieces of *size* letters."""
    markup, out = _Markup(native), []
    for at in range(0, len(text), size):
        out += markup.feed(text[at : at + size])
    out += markup.feed("", final=True)
    return "".join(piece for kind, piece in out if kind == "delta")


@pytest.mark.parametrize("how", WRITTEN)
@pytest.mark.parametrize("native", [True, False])
def test_every_way_to_write_a_call_is_one_and_never_on_the_screen(how, native) -> None:
    text, args = WRITTEN[how]
    for before in ("", "I'll read it.\n"):
        assert find(before + text, native) == ([("read_file", args)], before.strip())
        for size in (1, 4, 9, len(before + text)):
            assert _shown(before + text, native, size).strip() == before.strip(), (before, size)


CALL = '{"name": "read_file", "arguments": {"path": "notes.txt"}}'
GEMMA = "```tool_code\n{}\n```"
IN_A_BLOCK = {
    "gemma 3": GEMMA.format('read_file(path="notes.txt")'),
    "gemma 3, as its guide has it": GEMMA.format('print(read_file(path="notes.txt"))'),
    "gemma 3, with json": GEMMA.format(CALL),
    "json in a list": f"[{CALL}]",
    "json in a list in a block": f"```json\n[{CALL}]\n```",
    "a block of another name": f"```python\n{CALL}\n```",
}


@pytest.mark.parametrize("how", IN_A_BLOCK)
@pytest.mark.parametrize("native", [True, False])
def test_a_call_in_a_code_block_leaves_no_empty_one_behind(how, native) -> None:
    """Models without tools of their own put it there. The JSON was typed out, and when it had run
    an empty code block, or "[]", stood in its place."""
    text = IN_A_BLOCK[how]
    assert find(text, native) == ([("read_file", NOTES)], "")
    for size in (1, 7, len(text)):
        assert _shown(text, native, size) == "", size


def test_a_block_around_our_own_tags_goes_with_the_call() -> None:
    text = f"Let me look.\n\n```xml\n<tool>{CALL}</tool>\n```"
    assert find(text, native=False) == ([("read_file", NOTES)], "Let me look.")
    for size in (1, 7, len(text)):
        assert _shown(text, False, size).strip() == "Let me look.", size
    # One that can call tools shows how it is done.
    assert find(text, native=True) == ([], text) and _shown(text, True, 7) == text


def test_every_call_in_plain_json_counts() -> None:
    """Only the first did, and the others were what the person got as the answer."""
    write = '{"name": "write_file", "arguments": {"path": "b.txt", "content": "hi"}}'
    both = [("read_file", NOTES), ("write_file", {"path": "b.txt", "content": "hi"})]
    assert find(f"[{CALL}, {write}]", native=False) == (both, "")
    assert find(f"First:\n{CALL}\n\n{write}", native=False) == (both, "First:")
    # The second of these it wrote without having seen what came of the first.
    assert find(f"First:\n{CALL}\n\nThen:\n{write}", native=False) == (both[:1], "First:")
    # A list with something else in it is an example.
    mixed = f'[{CALL}, {{"name": "Ada"}}]'
    assert find(mixed, native=True) == ([], mixed)


def test_two_calls_in_one_message_are_both_there() -> None:
    text = "\n".join([WRITTEN["qwen 3.5"][0], WRITTEN["hermes"][0]])
    calls, rest = find(text, native=True)
    assert [name for name, _args in calls] == ["read_file", "read_file"] and rest == ""
    assert _shown(text, native=True, size=5).strip() == ""


@pytest.mark.parametrize(
    "written, meant",
    [
        (r"C:\Users\Ada\notes.txt", r"C:\Users\Ada\notes.txt"),
        (r"C:\Users\Ada\\", None),  # a mix of both can't be read
        (r"C:\\new\\test.txt", r"C:\new\test.txt"),
        (r"def \w+\(\d\)\n", "def \\w+\\(\\d\\)\n"),
        (r"say \"\d\"", r'say "\d"'),
        (r"del C:\Users\Ada\notes.txt", None),  # a line break in the middle of a command?
    ],
)
def test_backslashes_that_were_not_written_twice(written, meant) -> None:
    """What a model on Windows writes all day. It was told "not a JSON object", again and again."""
    text = 'Sure.\n<tool>{"name": "read_file", "arguments": {"path": "' + written + '"}}</tool>'
    calls, words = find(text, native=False)
    assert words == "Sure."
    assert calls == [("read_file", {"path": meant} if meant else {})]
    assert isinstance(calls[0][1], written_calls.Unreadable) is (meant is None)
    for decoder in (written_calls.JSON, written_calls.QUICK):
        with pytest.raises(ValueError):
            decoder.raw_decode('{"a": ' * 5000)  # and never a RecursionError


def test_words_about_the_marks_are_words() -> None:
    for text in (
        "Mistral writes [TOOL_CALLS] before a call, and Llama <function=name>. That is how the "
        "program that runs a model tells a call from the answer. The person never sees any of it, "
        "as long as that program knows the model, and it is why the marks are so odd.",
        "Use <function=no_such_tool>{}</function> for it.",
        'It looks like this: `<function=read_file>{"path": "a"}</function>`',
        '```xml\n<invoke name="read_file"><parameter name="path">a</parameter></invoke>\n```',
    ):
        assert find(text, native=True) == ([], text)
        assert _shown(text, native=True, size=3) == text


def test_half_a_file_is_not_written_when_the_reply_was_cut_off() -> None:
    text = "<tool_call>\n<function=write_file>\n<parameter=path>a.txt</parameter>\n<parameter=content>one\ntw"
    assert find(text, native=False)[0] == []


def test_small_slips_in_a_call_do_not_end_the_reply() -> None:
    """Both were shown as the answer, tags and all, and the model never heard that it went wrong."""
    line_break = (
        '<tool>{"name": "write_file", "arguments": {"path": "a", "content": "one\ntwo"}}</tool>'
    )
    assert find(line_break, False)[0] == [("write_file", {"path": "a", "content": "one\ntwo"})]
    quotes = (
        '<tool>{"name": "write_file", "arguments": {"path": "a", "content": "say "hi""}}</tool>'
    )
    [(name, args)] = find(quotes, native=False)[0]
    assert name == "write_file" and isinstance(args, written_calls.Unreadable)
    assert _shown(quotes, native=False, size=6) == ""


@pytest.mark.parametrize("fence", ["", "```json\n"])
def test_a_call_in_plain_json_is_not_typed_out_before_it_runs(fence) -> None:
    """A model without tool support writes a file that way. The person watched it as one long line
    of JSON, which then went away."""
    call = '{"name": "write_file", "arguments": {"path": "a.py", "content": "x = {\\"name\\": 1}"}}'
    text = f"I'll write it.\n{fence}{call}" + ("\n```" if fence else "")
    for size in (1, 6, len(text)):
        assert _shown(text, native=False, size=size).strip() == "I'll write it."
        # With tools of its own it only means it at the very end, and never in a code block.
        shown = _shown(text, native=True, size=size)
        assert shown == text if fence else shown.strip() == "I'll write it."
        assert _shown(text[15:], native=True, size=size) == ""
    # An example is there from its first letters on, not when it is complete.
    markup = _Markup(native=False)
    assert "".join(p for _k, p in markup.feed('```json\n{\n  "name": "my-app",\n  "ver')) != ""


def test_what_is_shown_is_what_is_kept_however_it_arrives() -> None:
    """A call behind words in the same line, or behind a piece that was only a space, was typed out
    first, and words behind "[TOOL_CALLS]…" were in the chat but never on the screen."""
    dice = random.Random(7)
    call = '{"name": "read_file", "arguments": {"path": "a.py"}}'
    ways = [*(text for text, _args in WRITTEN.values()), *IN_A_BLOCK.values()]
    ways += [
        call,
        f"```json\n{call}\n```",
        f"```xml\n<tool>{call}</tool>\n```",
        f"{call}\n{call}",
        "[1]: a, [x](y) and [{}]",
        "```sh\nls\n```",
        'Use `{"a": 1}`.',
        "```py\nd = {1: 2}\n```",
        "1 < 2 [x]",
        f"`<tool>{call}</tool>`",
        f"<tool>{call[:-1]}</tool>",
        f"[{call[:-1]}]",
        f"<|tool_call|>[{call}]<|/tool_call|>",
        f"<function_calls>\n<tool>{call}</tool>\n</function_calls>",
        f'{{"type": "function", "function": {call}}}',
        '{"arguments": {"path": "a.py"}, "name": "read_file"}',
        f"```tool_call\n{call}\n{call}\n```",
        "```tool_code\nx = read_file('a.py')\nprint(x)\n```",
        "The `<tool>` tag, and [TOOL_CALLS]",
        "Ends with a [",
    ]
    behind = (
        "",
        " Then I tell you.",
        "\n\nThen this.",
        "<|im_end|>",
        "<|im_end|>\n<|im_start|>user\nhi",
        "\n```\nDone, see [it](x).",
    )
    for native in (True, False):
        for before in ("", "Sure. ", "I look.\n\n", " ", "\n\n ", "First `x`.\n"):
            for text in (before + way + after for way in ways for after in behind):
                markup, out, at = _Markup(native), [], 0
                while at < len(text) and not markup.over:
                    size = dice.choice((1, 1, 2, 3, 5, 9, 30))
                    out += markup.feed(text[at : at + size])
                    at += size
                live = "".join(piece for kind, piece in out if kind == "delta")
                out += markup.feed("", final=True)
                shown = "".join(piece for kind, piece in out if kind == "delta")
                calls, kept = find(_until_turn_mark(text), native)
                assert shown.split() == kept.split(), (native, text)
                assert not calls or not {"a.py", "notes.txt"} & set(re.split(r"[^\w.]", live)), text


def test_a_chat_opened_again_shows_the_step_and_not_the_marks() -> None:
    said = "I'll read it.\n" + WRITTEN["qwen 3.5"][0]
    messages = [
        {"role": "user", "content": "read my notes"},
        {"role": "assistant", "content": said},
        {"role": "user", "content": "Tool result for read_file:\none\ntwo"},
        {"role": "assistant", "content": "Two lines."},
    ]
    shown = Gateway.render_messages(object(), messages)  # type: ignore[arg-type]
    assert [m["content"] for m in shown] == ["read my notes", "I'll read it.", "Two lines."]
    assert [step["name"] for step in shown[1]["tool_details"]] == ["read_file"]


def test_a_call_in_python_reads_like_any_other() -> None:
    """Of read_file("notes.txt") only the name was left, and the tool said that a path is missing."""
    for text in (
        'read_file("notes.txt")',
        'content = read_file("notes.txt")\nprint(content)',
        'print(default_api.read_file(path="notes.txt"))',
    ):
        assert find(GEMMA.format(text), native=False) == ([("read_file", NOTES)], ""), text
        assert find(GEMMA.format(text), native=True) == ([("read_file", NOTES)], ""), text
    lfm = "<|tool_call_start|>[read_file('notes.txt', start_line=2)]<|tool_call_end|>"
    assert find(lfm, native=True)[0] == [("read_file", {**NOTES, "start_line": 2})]
    assert find(GEMMA.format("for f in files:\n    read_file(f)"), native=False)[0] == []


def test_what_describes_a_tool_calls_none() -> None:
    described = (
        '{"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}'
    )
    for native in (True, False):
        assert find(described, native) == ([], described)
        assert _shown(described, native, 3) == described


def test_nearly_json_is_mended_but_never_a_text_without_its_end() -> None:
    assert written_calls.mended('{"a": ["b"}}')[0] == {"a": ["b"]}
    assert written_calls.mended("{'a': None, 'b': true,}")[0] == {"a": None, "b": True}
    assert written_calls.mended('{"content": "half a fi')[0] is None
    # In Python's strings \\t is a tab, and this is a folder.
    assert written_calls.mended(r"{'path': 'C:\temp\a.txt'}")[0] is None
