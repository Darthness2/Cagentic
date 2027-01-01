"""Tool calls that a model writes into its answer instead of making them.

Two kinds of models do that. Some can't call tools at all as far as the engine that runs them knows:
Gemma 3, Phi 4, and many of the files on Hugging Face. `how_to_call` tells them how to write a call
down, and `in_words` reads what they make of it. The others can, and now and then write one as text
all the same: Llama 3 behind a sentence, Qwen in the tags it was trained with, DeepSeek with its own
marks. `find` tells those from an example that the person asked for. What each family of models was
trained to write is in `written_calls`.

What a model writes after a call it writes without knowing what came out, so for the first kind a
call ends the reply. A real Gemma 3 said "I've added a reminder for tomorrow at 5pm" right behind
the call, before there was one, and would have said so just as well when it failed.
"""

from __future__ import annotations

import json
import re
from typing import NamedTuple

from . import written_calls
from .tools import _all_tools, _argument_schemas, _call_form, canonical_name
from .written_calls import BLOCKS, CALL_RX, Call, Unreadable

_ARGUMENT_KEYS = {"arguments", "args", "parameters"}


def in_code(text: str, at: int) -> bool:
    """Whether this place in an answer is inside a code block or behind a backtick: markup
    there is being talked about."""
    if text.count("```", 0, at) % 2 == 1:
        return True
    if text[at - 1 : at] != "`":
        return False
    # Not behind the backtick that ends the code: a call in a code block, with <|im_end|> right
    # behind it, was neither run nor kept off the screen.
    marks = re.findall("`+", text[text.rfind("\n", 0, at) + 1 : at])
    return len(marks[-1]) < 3 and marks.count(marks[-1]) % 2 == 1


# The tools of connected services that a model has been told of, by the names it knows them under.
CONNECTED: set[str] = set()


def is_tool(name: str) -> bool:
    return canonical_name(name) in _all_tools() or name in CONNECTED


def _ours(obj: object) -> Call | None:
    """The call this object is, if it calls one of our tools by name.

    An object with a name is not a call: {"name": "Ada", "age": 36} was run, and the person who
    had asked for an example got "unknown tool 'Ada'" instead. Nor is what describes a tool.
    """
    call = written_calls.as_call(obj)
    if call is None or not is_tool(call[0]) or not isinstance(obj, dict):
        return None
    inner = obj.get("function")
    keys = set(inner if isinstance(inner, dict) else obj)
    return call if "description" not in keys and (_ARGUMENT_KEYS & keys or len(keys) == 1) else None


def _named(call: Call) -> Call:
    """With a name for what was handed over without one, as in read_file("notes.txt")."""
    name, arguments = call
    if not any(isinstance(key, int) for key in arguments):
        return call
    takes = list(_argument_schemas().get(canonical_name(name), {}).get("properties") or {})
    return name, {
        takes[key] if isinstance(key, int) and key < len(takes) else str(key): value
        for key, value in arguments.items()
    }


# -- a model that can call tools --------------------------------------------------------------


def find(content: str, native: bool) -> tuple[list[Call], str]:
    """The calls a model wrote into its answer, and the answer without them.

    `native` is a model that can call tools properly. Its marks always mean a call. Plain JSON does
    when it is all it wrote, which is how some builds (qwen2.5-coder) call, or when the answer ends
    with it (see `at_the_end`). In a code block, or with words after it, it is an example the
    person asked for, and it used to be run.
    """
    if not native:
        found = in_words(content)
        return (found.calls, content[: found.begin].strip()) if found.calls else ([], content)
    calls: list[Call] = []
    kept: list[str] = []
    at = 0
    for m in CALL_RX.finditer(content):
        if m.start() < at or in_code(content, m.start()):
            continue
        read, end = written_calls.read(content, m)
        if m["tag"] not in ("tool", "tool_call"):
            read = [call for call in read if is_tool(call[0])]  # or it is told about one
        if read:
            calls += map(_named, read)
            kept.append(content[at : m.start()])
            at = end
    if calls:
        return calls, written_calls.WRAP_RX.sub("", "".join([*kept, content[at:]])).strip()
    calls, begin = at_the_end(content)
    return (calls, content[:begin].strip()) if calls else ([], content)


_SAYS_WITHIN = 120  # characters behind a mark, by which it says what it calls


def is_talked_about(text: str, mark: re.Match[str]) -> bool:
    """Whether a mark that nothing closes is only a word in the answer."""
    within = mark.end() + _SAYS_WITHIN
    return len(text) > within and not CALL_RX.search(text, mark.start(), within)


# -- a call that is still being written ---------------------------------------------------------

# A value that is complete, however it is written down: "path": "notes.txt" or path='notes.txt'.
_GIVEN_RX = re.compile(r"""\b(\w+)["']?\s*[:=]\s*(?:"((?:[^"\\\n]|\\.)*)"|'((?:[^'\\\n]|\\.)*)')""")
_WORD_RX = re.compile(r"[A-Za-z_]\w*(?=\W)")
_LINE_END_RX = re.compile(r"(?<!\\)(?:\\\\)*\\n|\n")
_HEAD = 2000  # characters that are looked through for the tool and what the call is about


class Underway:
    """A call that is still being written, for the line that says what is going on.

    Nobody can read any of it before it is complete, and a whole file takes a model minutes. All
    there was meanwhile was a sentence with a dot behind it, as if it were stuck.
    """

    def __init__(self) -> None:
        self.name, self.lines = "", 0
        self.args: dict[str, str] = {}  # those that are complete
        self._number: object = None
        self._head = self._tail = ""

    def add(self, number: object, name: str, piece: str) -> bool:
        """Take in the next *piece* of call *number*, which goes to the tool *name*, or "" for one
        that has to be found in the text. Whether anything new is known of it now."""
        if number != self._number:
            self.__init__()  # type: ignore[misc]
            self._number = number
        known = self.name, self.args, self.lines
        if len(self._head) < _HEAD:
            self._head += piece
            words = _WORD_RX.findall(self._head)
            self.name = name or self.name or next(filter(is_tool, words), "")
            given: dict[str, str] = {}
            for key, one, other in _GIVEN_RX.findall(self._head):
                given.setdefault(key, _said(one or other))
            self.args = given
        text = self._tail + piece
        self.lines += len(_LINE_END_RX.findall(text))
        self._tail = text[len(text.rstrip("\\")) :]  # half of a line's end
        return (self.name, self.args, self.lines) != known


def _said(text: str) -> str:
    try:
        return str(json.loads(f'"{text}"', strict=False))
    except ValueError:
        return text


# -- calls in plain JSON -------------------------------------------------------------------------


class _Unfinished:
    """What may still become a call, once more of the answer is there."""


_UNFINISHED = _Unfinished()


class _Read(NamedTuple):
    calls: list[Call]
    end: int


_KEY = r"""["'](?:%s)["']\s*:\s*"""
# An object that begins like a call, up to the end of its name. It may stand in another one.
_NAMED = (
    rf"""\{{\s*(?:{_KEY % "type"}["']function["']\s*,\s*)?(?:{_KEY % "function"}\{{\s*)?"""
    rf"""{_KEY % "name|function|tool"}["']([^"'\n]*)["']"""
)
_NAMED_RX = re.compile(rf"\[?\s*{_NAMED}")
# What there is of one before that name is complete: a few letters, or its arguments.
_BEGUN_RX = re.compile(r"""\s*(?:\[\s*)?(?:\{[\s"'\w:,.-]{0,60}){0,2}\Z""")
_ARGUMENTS_FIRST_RX = re.compile(rf"\s*(?:\[\s*)?\{{\s*{_KEY % 'arguments|args|parameters'}")


def _begins(text: str, at: int) -> bool:
    """Whether what begins here may be a call, for an answer that is still coming in."""
    if named := _NAMED_RX.match(text, at):
        return is_tool(named[1])
    return bool(_BEGUN_RX.match(text, at) or _ARGUMENTS_FIRST_RX.match(text, at))


def _json(text: str, at: int, final: bool) -> _Read | _Unfinished | None:
    """A call, or a list of them. None for any other JSON."""
    try:
        obj, end = (written_calls.JSON if final else written_calls.QUICK).raw_decode(text, at)
    except ValueError:
        if not final:
            return _UNFINISHED if _begins(text, at) else None
        named = _NAMED_RX.match(text, at)
        if not named or not is_tool(named[1]):
            return None
        # Its own end is missing, or the text behind it is taken for a part of it.
        for behind in ("\n\n", "\n", ""):
            part = text[at:].partition(behind)[0] if behind else text[at:]
            obj, length = written_calls.mended(part)
            if obj is not None:
                break
        end = at + length
    calls = [_ours(one) for one in (obj if isinstance(obj, list) else [obj])]
    ours = [call for call in calls if call]
    return _Read(ours, end) if ours and len(ours) == len(calls) else None


def _several(text: str, at: int, final: bool) -> _Read | _Unfinished | None:
    """The calls that stand here one behind the other, with nothing but a comma between them."""
    calls: list[Call] = []
    end = at
    while text[at : at + 1] in ("{", "["):
        read = _json(text, at, final)
        if not isinstance(read, _Read):
            return read
        calls, end = calls + read.calls, read.end
        at = _behind(text, end)
    return _Read(calls, end) if calls else None


def _behind(text: str, at: int) -> int:
    """Where the next thing begins: behind spaces, and what a model puts between two calls."""
    return len(text) - len(text[at:].lstrip(" \t\r\n;,"))


# -- a model that can call tools, and writes one as text -----------------------------------------

_LINE_RX = re.compile(r"^[ \t]*(?=\{|\[\s*(?:\{|\Z))", re.MULTILINE)
_BLOCK_RX = re.compile(r"\s*(?:(?P<fence>```)[\w-]*\s*)?(?=[{\[])")
_BLOCK_BEGINS_RX = re.compile(r"\s*(?:`{1,2}|```[\w-]*\s*)")


def at_the_end(text: str, since: int = 0, final: bool = True) -> tuple[list[Call], int]:
    """The calls in plain JSON that stand open at the end of an answer, or in a code block that is
    all of it, and where they, or what may still become one, begin (the length of the text if there
    is nothing). All before `since` is on the screen.

    Llama 3 says what it is going to do and then writes the call, and Ollama only takes it for one
    when nothing stands before it. The person read the JSON, and nothing was done.
    """
    if not text[:since].strip():
        block = _BLOCK_RX.match(text)
        if block and block["fence"]:
            read = _in_the_block(text, block.end(), final)
            if read:
                return (read.calls if isinstance(read, _Read) else []), 0
        elif not final and _BLOCK_BEGINS_RX.fullmatch(text):
            return [], 0
    # Nearly always there is none, and this is asked for every word.
    if text.find("{", since) < 0 and not text.rstrip().endswith("["):
        return [], len(text)
    for line in _LINE_RX.finditer(text, since):
        at = line.end()
        # Behind other JSON it is one of several, and the first of them was none.
        if in_code(text, at) or text[max(0, at - 80) : at].rstrip(" \t\r\n;,")[-1:] in ("}", "]"):
            continue
        read = _several(text, at, final)
        if isinstance(read, _Unfinished):
            return [], at
        if read and _behind(text, read.end) == len(text):
            return read.calls, at
    return [], len(text)


def _in_the_block(text: str, at: int, final: bool) -> _Read | _Unfinished | None:
    """The calls in a code block that begins the answer. With words behind it, it is an example."""
    read = _several(text, at, final)
    if not isinstance(read, _Read):
        return read
    behind = text[read.end :].strip()
    if not final and "```".startswith(behind):
        return _UNFINISHED
    return read if behind in ("", "```") else None


# -- a model that has no other way ------------------------------------------------------------


# One call, for as long as the model has the tool. The first is what a person asks for most.
_EXAMPLES: tuple[Call, ...] = (
    ("read_file", {"path": "notes.txt"}),
    ("web_search", {"query": "weather in Rome"}),
    ("reminder_add", {"text": "Water the plants", "when": "tomorrow 9:00"}),
    ("memory", {"op": "list"}),
)


def how_to_call(tools: list[dict]) -> str:
    """What a model without tool calls of its own is told: how to write one, and every tool it has.

    It knew their names and not what they take, in the middle of a long text. Asked to read a file,
    a real Gemma 3 4B made up what was in it; asked for a reminder, it said "I'll set it", and
    there was none. For the same reason this stands at the very end of its instructions.
    """
    functions = [tool["function"] for tool in tools]
    if not functions:
        return ""
    names = {fn["name"] for fn in functions}
    name, arguments = next(
        (call for call in _EXAMPLES if call[0] in names), (functions[0]["name"], {})
    )
    example = json.dumps({"name": name, "arguments": arguments})
    listed = "\n".join(f"- {_call_form(fn)}: {fn['description']}" for fn in functions)
    return f"""=== HOW YOU USE A TOOL ===
Only your tools can look something up or do something on this computer. To use one, write a line like this, and stop right there:

<tool>{example}</tool>

It is run, and the next message shows you what came out. Never write down a result yourself, and never say that something is done before you have seen its result.

Your tools, each with what it takes (? can be left out):
{listed}"""


class Found(NamedTuple):
    """What `in_words` found."""

    calls: list[Call]
    begin: int  # where they begin, or what may still become one; else the length of the text
    end: int
    over: bool = False  # it went on behind them, without knowing what came out


def _one_of(marks: tuple[str, ...]) -> str:
    return "|".join(re.escape(mark) for mark in sorted(marks, key=len, reverse=True))


# What stands around the marks of several calls, and what is left behind them.
_AROUND = tuple(m for m in BLOCKS if "calls" in m and m.startswith("<")) + tuple(
    m for m in written_calls.WRAPS if not m.startswith("</")
)
_CLOSING = (
    *(BLOCKS[m] for m in BLOCKS if m.startswith("<") and BLOCKS[m]),
    *(m for m in written_calls.WRAPS if m.startswith("</")),
    "<|/tool_call|>",
)
_MARKS = tuple(m for m in BLOCKS if m not in _AROUND and not m.startswith("`"))
_CLOSED_RX = re.compile(rf"(?:\s*(?:{_one_of(_CLOSING)}))+", re.IGNORECASE)
_STARTS_RX = re.compile(
    rf"(?P<mark>(?i:{_one_of(_MARKS)}))|(?P<around>(?i:{_one_of(_AROUND)}))"
    r"|^[ \t]*(?P<fence>```)(?P<language>[\w-]*)[ \t]*(?P<line>\n|\Z|(?=[{\[<]))"
    r"|(?P<json>\{|\[\s*(?=\{))"
    r"|^[ \t]*(?P<python>\[?[a-z]+(?:_[a-z]+)+\()",
    re.MULTILINE,
)
_BEGUN_LINE_RX = re.compile(r"^[ \t]*(\[?[a-z_]+)\Z", re.MULTILINE)
_OPEN_RX = re.compile(r"(?<!`)`{1,2}\Z|\[\s*\Z")


def in_words(text: str, since: int = 0, final: bool = True) -> Found:
    """The first call in an answer and those right behind it. `final` is False for a text that is
    still coming in, and all before `since` is on the screen."""
    at = since
    while m := _STARTS_RX.search(text, at):
        begin = next((m.start(kind) for kind in ("fence", "python") if m[kind]), m.start())
        read = _read(text, m, final)
        if isinstance(read, _Unfinished):
            return Found([], _with_backtick(text, begin), len(text))
        if read is None:
            at = m.end()
            continue
        calls, end = list(read.calls), _closed(text, read.end)
        while following := _STARTS_RX.match(text, _behind(text, end)):
            more = _read(text, following, final)
            if isinstance(more, _Unfinished):
                return Found([], _with_backtick(text, begin), len(text))
            if more is None:
                break
            calls, end = calls + more.calls, _closed(text, more.end)
        rest = text[_behind(text, end) :]
        over = bool(rest) and (following is not None or not _may_begin(rest))
        return Found(calls, _with_backtick(text, begin), end, over)
    begin = len(text)
    if not final:  # not even the first word of it may be there yet
        word, opening = _BEGUN_LINE_RX.search(text, since), _OPEN_RX.search(text, since)
        if word and _may_name_ours(word[1]) and not in_code(text, word.start(1)):
            begin = word.start(1)
        elif opening and not in_code(text, opening.start()):
            begin = opening.start()
    return Found([], begin, len(text))


def _with_backtick(text: str, begin: int) -> int:
    """A pair of them around the call goes with it."""
    return begin - (text[begin - 1 : begin] == "`" != text[begin : begin + 1])


def _closed(text: str, end: int) -> int:
    """Behind the marks that only close something."""
    closing = _CLOSED_RX.match(text, end)
    return closing.end() if closing else end


def _may_begin(rest: str) -> bool:
    """Whether this can be the beginning of a further call, or of what ends one."""
    begun = rest.lower()
    return (
        any(mark.startswith(begun) for mark in (*BLOCKS, *_AROUND, *_CLOSING, "```"))
        or bool(_OPEN_RX.fullmatch(rest))
        or _may_name_ours(rest)
    )


def _may_name_ours(word: str) -> bool:
    word = word.removeprefix("[")
    return any(name.startswith(word) for name in {*_all_tools(), *CONNECTED} if "_" in name)


def _read(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    """What begins at *m*: calls, something that is none, or something not finished yet."""
    if m["mark"]:
        return _in_marks(text, m, final)
    if m["around"]:
        at = _behind(text, m.end())
        if inside := _STARTS_RX.match(text, at):
            return _read(text, inside, final)
        return _UNFINISHED if not final and _may_begin(text[at:]) else None
    if m["fence"]:
        return _in_fence(text, m, final)
    if in_code(text, m.start()):
        return None
    return _json(text, m.start("json"), final) if m["json"] else _python_line(text, m, final)


def _in_marks(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    """A call in the way that some family of models was trained to write it, or in our own tag."""
    closing = BLOCKS[m["mark"].lower()]
    closed = re.compile(re.escape(closing), re.IGNORECASE).search(text, m.end())
    if closing and closed:
        calls = _marked(text[m.start() : closed.end()])
        if not calls or any(isinstance(arguments, Unreadable) for _name, arguments in calls):
            calls = _held(text[m.end() : closed.start()], sure=True) or calls
        return _Read(calls, closed.end()) if calls else None
    # Not closed yet, or never: some take the end of their turn for the end of the call.
    start = _behind(text, m.end())
    begins = CALL_RX.search(text, m.start(), m.end() + _SAYS_WITHIN)
    calling = bool(begins) or bool((name := _PYTHON_RX.match(text, start)) and is_tool(name[1]))
    if not calling:
        return None if final or is_talked_about(text, m) else _UNFINISHED
    if begins:
        quick = written_calls.JSON if final else written_calls.QUICK
        read, end = written_calls.read(text, begins, quick)
        if read and (final or not closing or not closing.startswith(text[end:].strip().lower())):
            return _Read([*map(_named, read)], end)
    if not final:
        return _UNFINISHED
    if text[start : start + 1] in ("{", "["):
        nearly = _json(text, start, final)
        return nearly if isinstance(nearly, _Read) else None
    calls = _held(text[start:].partition("\n")[0], sure=True)
    return _Read(calls, len(text)) if calls else None


def _marked(block: str) -> list[Call]:
    """The calls in a block that is whole."""
    calls: list[Call] = []
    at = 0
    for m in CALL_RX.finditer(block):
        if m.start() >= at:
            read, end = written_calls.read(block, m)
            calls, at = calls + [*map(_named, read)], end if read else at
    return calls


def _in_fence(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    """A code block that holds calls and nothing else."""
    if in_code(text, m.start("fence")):
        return None  # the end of one
    at = _behind(text, m.end())
    if at == len(text):
        return None if final else _UNFINISHED
    inside = _STARTS_RX.match(text, at)
    if inside and (inside["mark"] or inside["around"]):
        return _read(text, inside, final)
    language = m["language"].lower()
    sure = language.startswith("tool")
    if text[at] in "{[":
        read = _several(text, at, final)
        if isinstance(read, _Read):
            behind = text[read.end :].lstrip()
            if behind.startswith("```"):
                return _Read(read.calls, len(text) - len(behind) + 3)
            return (
                read if final and not behind else _UNFINISHED if "```".startswith(behind) else None
            )
    closed = _FENCE_END_RX.search(text, at)
    if closed or final:
        calls = _held(text[at : closed.start() if closed else len(text)], sure)
        if calls and (sure or not language or text[at] in "{["):
            return _Read(calls, closed.end() if closed else len(text))
        return None
    if sure:
        return _UNFINISHED
    if text[at] in "{[":
        return _UNFINISHED if _begins(text, at) else None
    word = _FIRST_WORD_RX.match(text, at)
    name = word[0] if word and text[word.end() : word.end() + 1] in ("", "(") else ""
    begun = text[at:].lower()
    marked = any(mark.startswith(begun) for mark in (*BLOCKS, *_AROUND, "```"))
    return _UNFINISHED if marked or (not language and name and _may_name_ours(name)) else None


_FENCE_END_RX = re.compile(r"^[ \t]*```", re.MULTILINE)
_FIRST_WORD_RX = re.compile(r"\[?[a-z_]+")


def _held(body: str, sure: bool) -> list[Call]:
    """The calls that a tag or a code block holds and nothing else, as JSON or as Python. `sure` is
    a place where only calls stand, so that short names count as well."""
    at = _behind(body, 0)
    read = _several(body, at, final=True)
    if isinstance(read, _Read) and _behind(body, read.end) == len(body):
        return read.calls
    named = _NAMED_RX.match(body, at)
    if sure and named and is_tool(named[1]):
        return [(named[1], Unreadable())]  # it hears that, and writes the call again
    calls = written_calls.python_calls(body)
    known = is_tool if sure else _long_name
    return [*map(_named, calls)] if all(known(name) for name, _arguments in calls) else []


# Gemma 3 was trained to write a call as Python, in a block of its own, and Llama as a list of them:
# [read_file(path="notes.txt")]. With an underscore in its name it can only be one of ours, where
# `sleep(5)` and `glob("*.py")` are what somebody asked an example of.
_PYTHON_RX = re.compile(r"\[?([a-z]+(?:_[a-z]+)*)\(")


def _long_name(name: str) -> bool:
    return "_" in name and (name in _all_tools() or name in CONNECTED)


def _python_line(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    name = _PYTHON_RX.match(text, m.start("python"))
    if name is None or not _long_name(name[1]):
        return None
    end = text.find("\n", m.end())
    if end < 0 and not final:
        return _UNFINISHED
    end = len(text) if end < 0 else end
    calls = _held(text[m.start("python") : end], sure=False)
    return _Read(calls, end) if calls else None
