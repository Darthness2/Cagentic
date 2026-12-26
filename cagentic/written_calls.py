"""Tool calls that a model writes into its answer instead of making them.

Two kinds of models do that. Some can't call tools at all as far as the engine that runs them knows:
Gemma 3, Phi 4, and many of the files on Hugging Face. `how_to_call` tells them how to write a call
down, and `in_words` reads what they make of it. The others can, and now and then write one as text
all the same: Llama 3 behind a sentence, Qwen in the tags it was trained with, DeepSeek with its own
marks. `find` tells those from an example that the person asked for.

What a model writes after a call it writes without knowing what came out, so a call ends the reply.
A real Gemma 3 said "I've added a reminder for tomorrow at 5pm" right behind the call, before there
was one, and would have said so just as well when it failed.
"""

from __future__ import annotations

import ast
import contextlib
import json
import re
from typing import Any, Iterator, NamedTuple

from .tools import _all_tools, _argument_schemas, _call_form, canonical_name

Call = tuple[str, Any]  # a tool and what it is called with, which should be an object

# A line break in the text of a file is one in the call as well, as small models write it.
_JSON = json.JSONDecoder(strict=False)
_ARGUMENT_KEYS = {"arguments", "args", "parameters"}
_BAR = r"[｜|]"

# <tool_call> is what Qwen and Hermes models were trained to write.
_TAG_RX = re.compile(r"<(tool|tool_call)>\s*(\{.*?\})\s*</\1>", re.DOTALL)
_FENCE_RX = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
_DEEPSEEK_RX = re.compile(
    rf"<{_BAR}tool▁call▁begin{_BAR}>"
    rf"\s*(?:function\s*<{_BAR}tool▁sep{_BAR}>\s*)?"
    rf"([A-Za-z_][\w-]*)"
    rf".*?```(?:json)?\s*(\{{.*?\}})\s*```"
    rf".*?<{_BAR}tool▁call▁end{_BAR}>",
    re.DOTALL,
)
_DEEPSEEK_WRAP_RX = re.compile(rf"<{_BAR}tool▁calls▁(?:begin|end){_BAR}>")


def in_code(text: str, at: int) -> bool:
    """Whether this place in an answer is inside a code block or behind a backtick: markup
    there is being talked about."""
    return text.count("```", 0, at) % 2 == 1 or text[at - 1 : at] == "`"


def is_tool(name: str) -> bool:
    return canonical_name(name) in _all_tools()


def _as_call(obj: object) -> Call | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("function")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("args") or obj.get("parameters") or {}
    if not isinstance(args, dict):
        return None
    return name, args


def _our_call(obj: object) -> Call | None:
    """The call this object is, if it calls one of our tools by name.

    An object with a name is not a call: {"name": "Ada", "age": 36} was run, and the person who
    had asked for an example got "unknown tool 'Ada'" instead.
    """
    call = _as_call(obj)
    if call is None or not is_tool(call[0]) or not isinstance(obj, dict):
        return None
    return call if _ARGUMENT_KEYS & set(obj) or len(obj) == 1 else None


# -- a model that can call tools --------------------------------------------------------------


def find(content: str, native: bool) -> tuple[list[Call], str]:
    """The calls a model wrote into its answer, and the answer without them.

    `native` is a model that can call tools properly. Its tags always mean a call. Plain JSON does
    when it is all it wrote, which is how some builds (qwen2.5-coder) call, or when the answer ends
    with it (see `at_the_end`). In a code block, or with words after it, it is an example the
    person asked for, and it used to be run.
    """
    if not native:
        calls, begin, _ = in_words(content)
        return (calls, content[:begin].strip()) if calls else ([], content)
    calls = []
    kept: list[str] = []
    at = 0
    for rx, name_group in ((_TAG_RX, 0), (_DEEPSEEK_RX, 1)):
        for m in rx.finditer(content):
            if in_code(content, m.start()):
                continue
            try:
                body = json.loads(m.group(2))
            except ValueError:
                continue
            call = (m.group(1), body) if name_group else _as_call(body)
            if call and isinstance(call[1], dict):
                calls.append(call)
                kept.append(content[at : m.start()])
                at = m.end()
        if calls:
            return calls, _DEEPSEEK_WRAP_RX.sub("", "".join([*kept, content[at:]])).strip()
    if content.lstrip()[:1] in ("{", "`"):
        for call, start, end in _objects(content):
            if not (content[:start] + content[end:]).strip():
                return [call], ""
    calls, begin = at_the_end(content)
    return (calls, content[:begin].strip()) if calls else ([], content)


def _objects(content: str) -> Iterator[tuple[Call, int, int]]:
    """Every object in an answer that calls one of our tools, those in a code block first."""
    fenced = [(m.start(1), m.end(1), m.start(), m.end()) for m in _FENCE_RX.finditer(content)]
    bare = ((m.start(), 0, m.start(), 0) for m in re.finditer("{", content))
    for at, limit, start, end in (*fenced, *bare):
        try:
            obj, stop = _JSON.raw_decode(content, at)
        except ValueError:
            continue
        if (call := _our_call(obj)) and not content[stop:limit].strip():
            yield call, start, end or stop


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


# -- a model that can call tools, going on to write one as text ----------------------------------

# An object that begins like a call, up to the end of its name, and the end of a text that may still
# turn into one.
_NAMED = (
    r"""\{\s*(?:["']type["']\s*:\s*["']function["']\s*,\s*)?"""
    r"""["'](?:name|function|tool)["']\s*:\s*["']([^"'\n]*)["']"""
)
_NAMED_RX = re.compile(_NAMED)
_NAMED_LINE_RX = re.compile(rf"^[ \t]*({_NAMED})", re.MULTILINE)
_BEGUN_LINE_RX = re.compile(r'^[ \t]*\{[\s"\w:,.-]{0,60}\Z', re.MULTILINE)
_BEGUN_RX = re.compile(r"""\s*(?:\{[\s"'\w:,.-]{0,60})?\Z""")


def at_the_end(text: str, since: int = 0) -> tuple[list[Call], int]:
    """The calls that stand open at the end of an answer, and where they, or what may still
    become one, begin (the length of the text if there is nothing). `since` is where a line starts.

    Llama 3 says what it is going to do and then writes the call, and Ollama only takes it for one
    when nothing stands before it. The person read the JSON, and nothing was done.
    """
    if text.find("{", since) < 0:  # nearly always, and this is asked for every word
        return [], len(text)
    for m in _NAMED_LINE_RX.finditer(text, since):
        if not is_tool(m[2]) or in_code(text, m.start(1)):
            continue
        calls, at = [], m.start(1)
        while text[at : at + 1] == "{":
            try:
                obj, at = _JSON.raw_decode(text, at)
            except ValueError:
                return [], m.start(1)  # not finished, or never a call: the end of the answer tells
            call = _our_call(obj)
            if call is None or not _ARGUMENT_KEYS & set(obj):
                break
            calls.append(call)
            at = _behind(text, at)
        if at == len(text) and calls:
            return calls, m.start(1)
    begun = _BEGUN_LINE_RX.search(text, since)
    return [], begun.start() if begun and not in_code(text, begun.start()) else len(text)


def _behind(text: str, at: int) -> int:
    """Where the next thing begins: behind spaces, and what a model puts between two calls."""
    return len(text) - len(text[at:].lstrip(" \t\r\n;,"))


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


class _Unfinished:
    """What may still become a call, once more of the answer is there."""


_UNFINISHED = _Unfinished()


class _Read(NamedTuple):
    calls: list[Call]
    end: int


_STARTS_RX = re.compile(
    r"<(?P<tag>tool|tool_call)>"
    rf"|(?P<deepseek><{_BAR}tool▁calls?▁begin{_BAR}>)"
    r"|^[ \t]*(?P<fence>```)[ \t]*(?P<language>[\w-]*)[ \t]*(?P<line>\n|\Z)"
    r"|(?P<object>\{)"
    r"|^[ \t]*(?P<python>\[?[a-z]+(?:_[a-z]+)+\()",
    re.MULTILINE,
)
_CALL_LANGUAGES = ("", "json", "tool", "tools", "tool_code", "tool_call", "tool_calls")


def in_words(text: str, since: int = 0, final: bool = True) -> tuple[list[Call], int, int]:
    """The first call in an answer and those right behind it, where they begin and where they end.

    Without one it is where a call may just be beginning, for a text that is still coming in
    (`final` is False), and otherwise the length of the text.
    """
    at = since
    while m := _STARTS_RX.search(text, at):
        begin = next((m.start(kind) for kind in ("fence", "python") if m[kind]), m.start())
        read = _read(text, m, final)
        if isinstance(read, _Unfinished):
            return [], begin, len(text)
        if read is None:
            at = m.end()
            continue
        calls, end = list(read.calls), read.end
        while following := _STARTS_RX.match(text, _behind(text, end)):
            more = _read(text, following, final)
            if isinstance(more, _Unfinished):
                return [], begin, len(text)
            if more is None:
                break
            calls, end = calls + more.calls, more.end
        return calls, begin, end
    # Not even the first word of it is there yet.
    word = None if final else _BEGUN_WORD_RX.search(text, since)
    if word and (word[1][0] == "`" or _may_name_ours(word[1])) and not in_code(text, word.start(1)):
        return [], word.start(1), len(text)
    return [], len(text), len(text)


_BEGUN_WORD_RX = re.compile(r"^[ \t]*(`{1,2}|\[[a-z_]*|[a-z_]+)\Z", re.MULTILINE)


def _may_name_ours(word: str) -> bool:
    word = word.lstrip("[")
    return any(name.startswith(word) for name in _all_tools() if "_" in name)


def _read(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    """What begins at *m*: calls, something that is none, or something not finished yet."""
    if m["tag"]:
        return _in_tag(text, m, final)
    if m["deepseek"]:
        return _in_marks(text, m, final)
    if m["fence"]:
        return _in_fence(text, m, final)
    if in_code(text, m.start()):
        return None
    return _object(text, m.start("object"), final) if m["object"] else _python_line(text, m, final)


def _in_tag(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    closing = f"</{m['tag']}>"
    end = text.find(closing, m.end())
    if end >= 0:
        calls = _calls_in(text[m.end() : end], sure=True)
        return _Read(calls, end + len(closing)) if calls else None
    # Not closed yet, or never: some go on with what they expect to come out.
    start = m.end() + len(text[m.end() :]) - len(text[m.end() :].lstrip())
    read = _object(text, start, final) if text[start : start + 1] == "{" else None
    if read is None:
        return None if final else _UNFINISHED
    if isinstance(read, _Read):
        behind = text[read.end :].strip()
        if not final and closing.startswith(behind):
            return _UNFINISHED
    return read


def _in_marks(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    wrapped = _DEEPSEEK_WRAP_RX.match(text, m.start())
    at = wrapped.end() if wrapped else m.start()
    calls: list[Call] = []
    while call := _DEEPSEEK_RX.match(text, _behind(text, at)):
        try:
            arguments = json.loads(call[2])
        except ValueError:
            break
        calls.append((call[1], arguments))
        at = call.end()
    closing = _DEEPSEEK_WRAP_RX.match(text, _behind(text, at))
    if closing and calls:
        return _Read(calls, closing.end())
    if not final:
        return _UNFINISHED
    return _Read(calls, at) if calls else None


def _in_fence(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    language = m["language"].lower()
    if in_code(text, m.start("fence")):
        return None  # the end of a block
    if language not in _CALL_LANGUAGES:
        begun = not final and not m["line"] and any(x.startswith(language) for x in _CALL_LANGUAGES)
        return _UNFINISHED if begun else None
    end = text.find("```", m.end())
    if end >= 0:
        calls = _calls_in(text[m.end() : end], sure=language.startswith("tool"))
        return _Read(calls, end + 3) if calls else None
    body = text[m.end() :]
    if final:
        calls = _calls_in(body, sure=language.startswith("tool"))
        return _Read(calls, len(text)) if calls else None
    if language.startswith("tool") or _BEGUN_RX.match(body):
        return _UNFINISHED
    body = body.lstrip()
    if body.startswith("{"):
        named = _NAMED_RX.match(body)
        return _UNFINISHED if named and is_tool(named[1]) else None
    return _UNFINISHED if _may_name_ours(body.partition("(")[0]) else None


def _object(text: str, at: int, final: bool) -> _Read | _Unfinished | None:
    try:
        obj, end = _JSON.raw_decode(text, at)
    except ValueError:
        named = _NAMED_RX.match(text, at)
        if not final:
            begun = is_tool(named[1]) if named else _BEGUN_RX.match(text, at)
            return _UNFINISHED if begun else None
        if not named or not is_tool(named[1]):
            return None
        # Its own end is missing, or the text behind it is taken for a part of it.
        for behind in ("\n\n", "\n", ""):
            obj, length = _mended(text[at:].partition(behind)[0] if behind else text[at:])
            if obj is not None:
                break
        end = at + length
    call = _our_call(obj)
    return _Read([call], end) if call else None


def _mended(text: str) -> tuple[object, int]:
    """An object that is nearly one, and how long it is: with a bracket forgotten or of the wrong
    kind, a comma too many, or the quotes of Python. None if it can't be told what is meant.

    A real Gemma 3 wrote `"tags": ["personal"}}`. The person read that, and had no reminder.
    """
    out: list[str] = []
    ends: list[str] = []
    quote, escaped, length = "", False, 0
    for length, letter in enumerate(text, 1):
        if quote:
            if escaped or letter == "\\":
                escaped = not escaped
            elif letter == quote:
                quote = ""
        elif letter in "\"'":
            quote = letter
        elif letter in "{[":
            ends.append("}" if letter == "{" else "]")
        elif letter in "}]":
            if letter not in ends:
                continue
            while out[-1] in ", \t\r\n":
                out.pop()
            while (end := ends.pop()) != letter:
                out.append(end)
        out.append(letter)
        if not ends:
            break
    whole = "".join(out) + quote + "".join(reversed(ends))
    with contextlib.suppress(ValueError):
        return json.loads(whole, strict=False), length
    with contextlib.suppress(ValueError, SyntaxError, RecursionError, MemoryError):
        return ast.literal_eval(whole), length
    return None, length


def _calls_in(body: str, sure: bool) -> list[Call]:
    """The calls that a tag or a code block holds and nothing else, as JSON or as Python."""
    calls: list[Call] = []
    at = _behind(body, 0)
    while body[at : at + 1] == "{":
        read = _object(body, at, final=True)
        if not isinstance(read, _Read):
            named = _NAMED_RX.match(body, at)
            # It goes on as it is. The model hears that it can't be read, and writes it again.
            unread = sure and named and is_tool(named[1])
            return [(named[1], body[named.end() :])] if named and unread else []
        calls += read.calls
        at = _behind(body, read.end)
    return calls if calls and at == len(body) else _python_calls(body, sure)


# Gemma 3 was trained to write a call as Python, in a block of its own, and Llama as a list of them:
# [read_file(path="notes.txt")]. With an underscore in its name it can only be one of ours, where
# `sleep(5)` and `glob("*.py")` are what somebody asked an example of.
_PYTHON_RX = re.compile(r"\[?([a-z]+(?:_[a-z]+)+)\(")


def _python_line(text: str, m: re.Match[str], final: bool) -> _Read | _Unfinished | None:
    name = _PYTHON_RX.match(text, m.start("python"))
    if name is None or name[1] not in _all_tools():
        return None
    end = text.find("\n", m.end())
    if end < 0 and not final:
        return _UNFINISHED
    end = len(text) if end < 0 else end
    calls = _python_calls(text[m.start("python") : end], sure=False)
    return _Read(calls, end) if calls else None


def _python_calls(code: str, sure: bool) -> list[Call]:
    """`read_file(path="notes.txt")`, also in print(…) or a list, as calls. `sure` is a place where
    only calls stand, so that short names count as well."""
    try:
        lines = ast.parse(code.strip()).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    calls: list[Call] = []
    for line in lines:
        value = line.value if isinstance(line, (ast.Expr, ast.Assign)) else None
        for one in value.elts if isinstance(value, ast.List) else [value]:
            call = _python_call(one, sure)
            if call is None:
                return []  # a program
            calls.append(call)
    return calls


def _python_call(node: ast.AST | None, sure: bool) -> Call | None:
    while (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
        and len(node.args) == 1
    ):
        node = node.args[0]
    if not isinstance(node, ast.Call):
        return None
    # Gemini's kind of it is default_api.read_file(…).
    name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
    if not (is_tool(name) if sure else "_" in name and name in _all_tools()):
        return None
    takes = _argument_schemas().get(canonical_name(name), {}).get("properties") or {}
    arguments: dict[str, object] = {}
    try:
        for key, value in zip(takes, node.args, strict=False):
            arguments[key] = ast.literal_eval(value)
        for word in node.keywords:
            if word.arg is None:
                return None
            arguments[word.arg] = ast.literal_eval(word.value)
    except (ValueError, SyntaxError, TypeError):
        return None  # a variable: written about, not called
    return name, arguments
