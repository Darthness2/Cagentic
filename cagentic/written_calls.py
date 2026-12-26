"""The calls that a model writes into its answer, in the way it was trained to write them.

Whatever runs a model makes tool calls of these, if it knows the model. Of a file from Hugging Face
it often doesn't, and then they come as text: a person read "<function=read_file>" as the answer,
and nothing happened.

    <tool_call>{"name": NAME, "arguments": {…}}</tool_call>        Qwen 3, Granite 4, Hermes
    <function=NAME><parameter=KEY>…</parameter></function>         Qwen 3.5 and Coder, Nemotron
    <function=NAME>{…}</function>, <|python_tag|>{"name": …}       Llama 3
    <tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value>    GLM
    <|tool_call>call:NAME{KEY:<|"|>…<|"|>}<tool_call|>             Gemma 4
    <|tool_call_start|>[NAME(KEY="…")]<|tool_call_end|>            LFM
    [TOOL_CALLS]NAME[ARGS]{…}, [TOOL_CALLS][{"name": …}]           Mistral
    <|tool_call|>[{"name": …}]                                     Granite 3, Phi
    <invoke name="NAME"><parameter name="KEY">…</parameter>        MiniMax
    <｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME {…}              DeepSeek
    ```tool_code, and in the block NAME(KEY="…") or JSON           Gemma 3

<tool>, with JSON in it, is our own, for a model that has no way of its own.

A leaf. Which tools there are, and whether a call that stands in a code block is only being talked
about, is for `engine` to know.
"""

from __future__ import annotations

import ast
import json
import re
from json.scanner import py_make_scanner  # type: ignore[attr-defined]
from typing import Any

Call = tuple[str, dict]

_BAR = r"[｜|]"
CALL_RX = re.compile(
    r"<(?P<tag>tool|tool_call|tools)>\s*(?=[{\[])"
    r"|<tool_call>\s*(?P<glm>[\w.-]+)\s*(?=<arg_key>|</tool_call>)"
    r'|<(?:function=|invoke name=")(?P<xml>[\w.-]+)"?>'
    r"|<\|tool_call>\s*call:(?P<gemma>[\w.-]+)\s*(?=\{)"
    r"|<\|tool_call_start\|>\s*(?P<python>)(?=\[)"
    r"|(?:\[TOOL_CALLS\]|<\|(?:python_tag|tool_call)\|>)\s*"
    r"(?:(?=[{\[])|(?P<mistral>[\w.-]+)(?:\[CALL_ID\]\w+)?(?:\[ARGS\])?\s*(?=\{))"
    rf"|<{_BAR}tool▁call▁begin{_BAR}>\s*(?:function\s*<{_BAR}tool▁sep{_BAR}>\s*)?"
    rf"(?P<deepseek>[A-Za-z_][\w-]*)\s*(?:<{_BAR}tool▁sep{_BAR}>)?\s*(?:```(?:json)?)?\s*(?=\{{)"
    r"|```(?P<block>tool_(?:code|call|use))\b\s*"
)
# What begins a call, for the screen, and what ends it. "" is the end of the reply.
BLOCKS = {
    "<tool>": "</tool>",
    "<tools>": "</tools>",
    "<tool_call>": "</tool_call>",
    "<function=": "</function>",
    "<invoke name=": "</invoke>",
    "<|tool_call>": "<tool_call|>",
    "<|tool_call_start|>": "<|tool_call_end|>",
    "[tool_calls]": "",
    "<|python_tag|>": "",
    "<|tool_call|>": "",
    "<|tool▁calls▁begin|>": "<|tool▁calls▁end|>",
    "<|tool▁call▁begin|>": "<|tool▁call▁end|>",
    "<｜tool▁calls▁begin｜>": "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>": "<｜tool▁call▁end｜>",
    "```tool_code": "```",
    "```tool_call": "```",
    "```tool_use": "```",
}
# What stands around one that shows itself by what is inside. Some models forget the first of them.
WRAPS = (
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<function_calls>",
    "</function_calls>",
    "</tool_call>",
)
# With the call gone, all of these say nothing.
WRAP_RX = re.compile(
    r"</?(?:tool|tools|tool_calls?|function_calls|minimax:tool_call)>"
    r"|<\|/tool_call\|>|<tool_call\|>|<\|tool_call_end\|>"
    rf"|<{_BAR}tool▁calls?▁(?:begin|end){_BAR}>"
)

_XML_RX = re.compile(
    r'<parameter(?:=| name=")([\w.-]+)[^>]*>\n?(.*?)\n?(?:</parameter>|(?=<parameter)|\Z)',
    re.DOTALL,
)
_GLM_RX = re.compile(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_XML_END_RX = re.compile("</function>|</invoke>|</tool_call>")
_NAME_RX = re.compile(r'"name"\s*:\s*"([\w.-]+)"')
_BETWEEN_RX = re.compile(r"[\s,;`]*")
_STRING_RX = re.compile(r'"((?:[^"\\]|\\.)*)"', re.DOTALL)
_ESCAPE_RX = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')
_DRIVE_RX = re.compile(r"\b[A-Za-z]:\\(?!\\)")
_PATH_RX = re.compile(r'"([A-Za-z]:(?:\\[^\\/:*?"<>|\n]+)+\\?)"')


class _Decoder(json.JSONDecoder):
    r"""JSON as small models write it: the line breaks of a file as they are, and C:\Users or \d+
    with one backslash.

    The second was answered with "not a JSON object", and then it came the same way again.
    """

    def raw_decode(self, s: str, idx: int = 0) -> tuple[Any, int]:
        try:
            return super().raw_decode(s, idx)
        except ValueError:
            try:
                return _LOOSE.raw_decode(s, idx)
            except RecursionError as err:  # hundreds of open brackets
                raise ValueError(str(err)) from err


def _string(text: str, at: int, strict: bool) -> tuple[str, int]:
    """The string whose first letter is at `at`, and where it ends."""
    try:
        return _LINES.raw_decode(text, at - 1)
    except ValueError:
        # The "\n" of C:\Users\notes is no line break, and a folder's last backslash hides no quote.
        if path := _PATH_RX.match(text, at - 1):
            return path[1], path.end()
        m = _STRING_RX.match(text, at - 1)
        # In "del C:\Users\notes" it can be either, and a command must not be guessed.
        if m is None or _DRIVE_RX.search(m[1]):
            raise
        twice = _ESCAPE_RX.sub(lambda e: e[0] if len(e[0]) > 1 else r"\\", m[0])
        return _LINES.raw_decode(twice)[0], m.end()


JSON = _Decoder(strict=False)
_LINES, _LOOSE = json.JSONDecoder(strict=False), json.JSONDecoder(strict=False)
_LOOSE.parse_string = _string  # type: ignore[attr-defined]
_LOOSE.scan_once = py_make_scanner(_LOOSE)  # type: ignore[attr-defined]


class Unreadable(dict):
    """The arguments of a call that didn't come as an object: it is answered, never run."""


def arguments(raw: Any) -> dict:
    """What a model sent as a tool's arguments, as the object every tool takes.

    Nothing at all ("" or null) is how some models call a tool that needs none. Anything else
    that isn't an object used to go on as it was: a list of paths ended the turn, was saved
    with the chat, and then neither that chat nor the app would open again.
    """
    if isinstance(raw, str):
        try:
            raw = JSON.decode(raw) if raw.strip() else {}
        except ValueError:
            return Unreadable()
    if raw is None or raw == []:
        return {}
    return raw if isinstance(raw, dict) else Unreadable()


def as_call(obj: Any) -> Call | None:
    """A JSON object that has a name, as the call it may be."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]  # {"type": "function", "function": {"name": …}}
    name = obj.get("name") or obj.get("tool") or obj.get("function")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("args") or obj.get("parameters") or {}
    if isinstance(args, str):
        args = arguments(args)
    return (name, args) if isinstance(args, dict) else None


def read(text: str, m: re.Match) -> tuple[list[Call], int]:
    """The calls behind a mark that `CALL_RX` found, and where they end.

    Without its closing mark only JSON counts, which shows by itself that it is whole: half a file
    is not to be written because the reply was cut off in the middle of it.
    """
    at = m.end()
    calls: list[Call]
    if name := m["xml"] or m["glm"]:
        closing = _XML_END_RX.search(text, at)
        if closing is None:
            return [], at
        body = text[at : closing.start()]
        if m["xml"] and body.lstrip().startswith("{"):
            return [(name, arguments(body))], closing.end()
        return [(name, dict((_XML_RX if m["xml"] else _GLM_RX).findall(body)))], closing.end()
    if name := m["gemma"]:
        end = text.find("<tool_call|>", at)
        return ([(name, _gemma(text[at:end]))], end) if end >= 0 else ([], at)
    if m["block"]:
        end = text.find("```", at)
        body = text[at : end if end >= 0 else len(text)].strip()
        if body[:1] in ("{", "["):
            objects = arguments(f'{{"calls": {body}}}').get("calls")
            found = [as_call(o) for o in (objects if isinstance(objects, list) else [objects])]
            calls = [call for call in found if call]
        else:
            # Each on a line of its own, and some in a print().
            lines = (re.sub(r"^print\((.*)\)$", r"\1", line.strip()) for line in body.splitlines())
            calls = _python(f"[{', '.join(filter(None, lines))}]")
        return calls, end + 3 if end >= 0 else len(text)
    if m["python"] is not None:
        end = text.find("<|tool_call_end|>", at)
        return _python(text[at : end if end >= 0 else len(text)]), end if end >= 0 else len(text)
    calls = []
    while text[at : at + 1] in ("{", "["):
        try:
            found, at = JSON.raw_decode(text, at)
        except ValueError:
            # A call all the same: told that it can't be read, the model writes it once more.
            end = text.find(f"</{m['tag']}>", at)
            if end >= 0 and (called := _NAME_RX.search(text, at, end)):
                return [*calls, (called[1], Unreadable())], end
            break
        if name := m["mistral"] or m["deepseek"]:
            calls.append((name, found))
        else:
            for obj in found if isinstance(found, list) else [found]:
                # <tools> is also where a model was told which there are, with their "parameters".
                if m["tag"] != "tools" or (isinstance(obj, dict) and "arguments" in obj):
                    calls += [call] if (call := as_call(obj)) else []
        at = _BETWEEN_RX.match(text, at).end()  # type: ignore[union-attr]
    return calls, at


def _gemma(body: str) -> dict:
    """{path:<|"|>notes.txt<|"|>,lines:3}: JSON, but for the quotes."""
    out = ""
    for n, part in enumerate(body.split('<|"|>')):
        out += json.dumps(part) if n % 2 else re.sub(r"([{,]\s*)([\w.-]+)\s*:", r'\1"\2":', part)
    return arguments(out)


def _python(body: str) -> list[Call]:
    """[read_file(path="notes.txt")], as in Python."""
    try:
        tree = ast.parse(body.strip(), mode="eval").body
        return [
            (ast.unparse(call.func), {k.arg: _value(k.value) for k in call.keywords if k.arg})
            for call in (tree.elts if isinstance(tree, ast.List) else [tree])
            if isinstance(call, ast.Call)
        ]
    except (ValueError, SyntaxError, RecursionError, MemoryError):
        return []


def _value(node: ast.expr) -> Any:
    names = {"true": True, "false": False, "null": None}
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    return ast.literal_eval(node)
