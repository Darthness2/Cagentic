"""What an MCP server says, as a model can read it: the tools it has, and what they answer.

- A tool is told with what it takes, in the short form of TypeScript. The model used to get the
  names alone. It guessed the arguments, and the server refused them.
- As much of it as there is room for. Sixty tools were listed and the rest passed over without a
  word, while a page about each of a hundred is more than a small local model can hold.
- An answer can be a picture, a file, a link, or data without any text.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable
from typing import Any

from . import mcp_catalog
from .fmt import fmt_bytes

# All of a server's tools at once, in characters. Some have a hundred, with a page about each, and
# that is more than a small local model can read.
_ROOM = 8000
# The pictures a model can be shown.
_PICTURES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
PICTURE_HERE = "(image attached)"  # the words the engine looks for, for a model that can't see


def call_form(tool: dict) -> str:
    """search(query: string, limit?: integer = 10): all it takes to call a tool.

    The model was told the names alone, guessed what to send, and the server refused it.
    """
    schema = _schema(tool)
    # A schema can go on for pages. Then what is inside of what it takes is left out.
    for deep in (4, 2, 1):
        form = f"{tool.get('name')}({_fields(schema, schema, deep)})"
        if len(form) <= 1200:
            break
    return form


def _schema(tool: dict) -> dict:
    schema = tool.get("inputSchema")
    return schema if isinstance(schema, dict) else {}


def _fields(schema: dict, root: dict, deep: int) -> str:
    takes, needs = schema.get("properties"), schema.get("required")
    takes = takes if isinstance(takes, dict) else {}
    needs = needs if isinstance(needs, list) else []
    fields = []
    for name in sorted(takes, key=lambda name: name not in needs):
        spec = takes[name] if isinstance(takes[name], dict) else {}
        field_ = f"{name}{'' if name in needs else '?'}: {_type(spec, root, deep)}"
        if isinstance(spec.get("default"), (str, int, float)) and spec["default"] != "":
            field_ += f" = {json.dumps(spec['default'], ensure_ascii=False)}"
        fields.append(field_)
    return ", ".join(fields)


def _type(spec: Any, root: dict, deep: int) -> str:
    """A JSON schema the way TypeScript writes it, which models know and which is short."""
    if isinstance(spec, dict) and isinstance(spec.get("$ref"), str):
        spec, deep = defined(spec["$ref"], root), deep - 1
    if not isinstance(spec, dict) or deep < 0:
        return "any"
    if "const" in spec:
        return json.dumps(spec["const"], ensure_ascii=False)
    if isinstance(choices := spec.get("enum"), list):
        shown = [json.dumps(choice, ensure_ascii=False) for choice in choices[:20]]
        return " | ".join(shown + ["…"] * (len(choices) > 20))
    if isinstance(either := spec.get("anyOf") or spec.get("oneOf"), list):
        return " | ".join(dict.fromkeys(_type(one, root, deep - 1) for one in either))
    kind = spec.get("type")
    if isinstance(kind, list):
        return " | ".join(map(str, kind))
    if kind == "array":
        inner = _type(spec.get("items"), root, deep - 1)
        return f"({inner})[]" if " | " in inner else f"{inner}[]"
    if kind == "object" or "properties" in spec:
        inner = _fields(spec, root, deep - 1) if deep > 0 else ""
        return f"{{{inner}}}" if inner else "object"
    return str(kind or "any")


def defined(ref: str, root: dict) -> Any:
    at: Any = root
    for part in ref.split("/")[1:]:
        at = at.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(at, dict) else None
    return at


def own_name(server: str, tool: str) -> str:
    """What a tool of a service is called among all the others: notion_search.

    Within what every provider takes as a name. Many services begin each name with their own.
    """

    def plain(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")

    service, name = plain(server), plain(tool)
    bare = name.lower().replace("-", "_")
    if not bare.startswith(service.lower().replace("-", "_") + "_"):
        name = f"{service}_{name}"
    return name[:64]


def tool_in_words(server: str, tool: str) -> str:
    """Notion: create pages. For the step on the page, where "notion/notion-create-pages" stood."""
    words = re.sub(r"[_\-]+", " ", tool).strip()
    service = re.sub(r"[_\-]+", " ", server).strip()
    if words.lower().startswith(service.lower() + " "):
        words = words[len(service) + 1 :]
    return f"{mcp_catalog.named(server)}: {words}"


def one_line(text: Any, limit: int) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _in_full(tool: dict) -> str:
    lines = [f"- {call_form(tool)}"]
    if about := one_line(tool.get("description"), 600):
        lines.append(f"  {about}")
    takes = _schema(tool).get("properties")
    for name, spec in takes.items() if isinstance(takes, dict) else ():
        if about := one_line(isinstance(spec, dict) and spec.get("description"), 300):
            lines.append(f"  {name}: {about}")
    return "\n".join(lines)


def _in_short(tool: dict) -> str:
    about = one_line(tool.get("description"), 120)
    return f"- {call_form(tool)}" + (f": {about}" if about else "")


def describe_tools(server: str, tools: list[dict], query: str = "") -> str:
    """A server's tools, or those with a word of *query*, in as much detail as there is room for."""
    named = [tool for tool in tools if tool.get("name") == query.strip()]
    words = query.lower().split()
    found = named or [
        tool
        for tool in tools
        if not words
        or any(w in f"{tool.get('name')} {tool.get('description')}".lower() for w in words)
    ]
    names = ", ".join(str(tool.get("name")) for tool in tools)
    if not found:
        return f'No tool of {server} says "{query}". It has: {one_line(names, _ROOM)}'
    head = f"{server} has {len(tools)} tool{'' if len(tools) == 1 else 's'}"
    if len(found) < len(tools):
        head += f", {len(found)} for this"
    head += '. Call one with mcp_call, with what it takes under "arguments":\n'
    for form in (_in_full, _in_short, lambda tool: f"- {call_form(tool)}"):
        text = "\n".join(map(form, found))
        if len(text) <= _ROOM:
            return head + text
    return (
        f"{head}{one_line(', '.join(str(tool.get('name')) for tool in found), _ROOM)}\n"
        "There are too many to say what they take. For that, call mcp_list_tools again with a word "
        'or the name of a tool as "query".'
    )


def wrong_call(server: str, tools: list[dict], name: str, arguments: Any) -> str:
    """Why this call can't work, going by the server's own list, or ""."""
    tool = next((tool for tool in tools if tool.get("name") == name), None)
    if tool is None:
        names = [str(tool.get("name")) for tool in tools]
        near = difflib.get_close_matches(name, names, n=5, cutoff=0.4)
        return f"{server} has no tool called {name}. " + (
            f"The nearest are: {', '.join(near)}."
            if near
            else f"It has: {one_line(', '.join(names), 1500)}"
        )
    if not isinstance(arguments, dict):
        return f'"arguments" isn\'t an object. What it holds: {call_form(tool)}'
    needs = _schema(tool).get("required")
    missing = [key for key in needs if key not in arguments] if isinstance(needs, list) else []
    if missing:
        named = ", ".join(map(str, missing))
        return f"What {name} needs is missing: {named}. It takes: {call_form(tool)}"
    return ""


_STAND_IN = re.compile(
    r"<[\w \-]*(id|url)>|(your|insert|some|example)[_\- ][\w\- ]*(id|url)([_\- ]here)?",
    re.IGNORECASE,
)


def stand_in(arguments: Any, key: str = "") -> str:
    """An id that is only a place for one, as "your_page_id", or "".

    A small model that is shown `parent: {page_id}` fills it in, needed or not. The service then
    refuses a page that could have been made, after the person had said yes to it.
    """
    if isinstance(arguments, dict):
        inside = ((value, str(name)) for name, value in arguments.items())
    elif isinstance(arguments, list):
        inside = ((value, key) for value in arguments)
    else:
        if not isinstance(arguments, str) or not key.lower().endswith(("id", "ids", "url", "urls")):
            return ""
        return arguments if _STAND_IN.fullmatch(arguments.strip()) else ""
    return next((found for value, name in inside if (found := stand_in(value, name))), "")


_SEARCHES = re.compile(r"search|find|query", re.IGNORECASE)
_OPENS = re.compile(r"fetch|get|read|retrieve|open", re.IGNORECASE)
_A_PLACE = re.compile(r"(id|url|uri|key|slug)$", re.IGNORECASE)
_A_HIT = re.compile(r"\w{4}[\s\S]*\d")
# All that `next_step` says, to the letter. It is for the model, so a step on the page leaves it out,
# and nothing else may look like it, or a stranger's page could hide words from the person.
_NEXT_STEP = re.compile(
    r"\n\[Not from the service\."
    r"(?: These are only hits\. Open the one that fits(?: with [\w-]+)? now, without asking, then"
    r" answer from what it says\.)?"
    r"(?: This search was limited by [\w, -]+\. If nobody asked for that, and the right one is"
    r" missing, search again without it\.)?\]$"
)


def without_next_step(said: str) -> str:
    return _NEXT_STEP.sub("", said)


def next_step(server: str, tools: list[dict], tool: dict, given: dict, said: str) -> str:
    """What to do with the answer of a search, for models that stop there, or "".

    Qwen3 4B, asked when the flight leaves, searched, named the two pages it found and asked whether
    it should open one. In the system prompt the same words changed nothing: they stood too far back.
    It also limited the search to pages made since today, and what such a search doesn't find looks
    like it isn't there.
    """
    if not _SEARCHES.search(str(tool.get("name") or "")):
        return ""
    opens = []
    for one in tools:
        name, needs = str(one.get("name") or ""), _schema(one).get("required")
        if _OPENS.search(name) and not _SEARCHES.search(name) and isinstance(needs, list):
            if len(needs) == 1 and _A_PLACE.search(str(needs[0])):
                opens.append(own_name(server, name))
    words = ""
    if opens and _A_HIT.search(said):
        which = f" with {opens[0]}" if len(opens) == 1 else ""
        words += (
            f" These are only hits. Open the one that fits{which} now, without asking, then answer"
            " from what it says."
        )
    limits = [key for key, value in given.items() if value and isinstance(value, (dict, list))]
    if limits:
        named = re.sub(r"[^\w, -]", "", ", ".join(limits))
        words += (
            f" This search was limited by {named}. If nobody asked for that, and the right one is"
            " missing, search again without it."
        )
    return f"\n[Not from the service.{words}]" if words else ""


def as_it_takes(tool: dict, given: dict, as_type: Callable[[Any, dict], Any]) -> dict:
    """The arguments in the types the tool asks for. Models write "5" for 5, and null or nothing for
    what they leave out, and servers refuse the whole call for it."""
    schema, sent = _schema(tool), {}
    takes, needs = schema.get("properties"), schema.get("required") or []
    for key, value in given.items():
        if value == {} and isinstance(needs, list) and key not in needs:
            continue  # "parent": {}, for a page that goes nowhere in particular
        spec = takes.get(key) if isinstance(takes, dict) else None
        kind = spec.get("type") if isinstance(spec, dict) else None
        # Of one type only: where a text or nothing may stand, "5" is the text.
        if isinstance(kind, str):
            value = as_type(value, {"type": kind})
            if value is None and kind != "null" and key not in needs:
                continue
        sent[key] = value
    return sent


def read_result(result: dict) -> tuple[str, list[str]]:
    """A tool's answer as text, and the pictures in it. A failure begins with "ERROR:"."""
    parts: list[str] = []
    pictures: list[str] = []
    for item in result.get("content") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            parts.append(str(item.get("text") or ""))
        elif kind in ("image", "audio"):
            parts.append(_file(item, item.get("data"), pictures))
        elif kind == "resource":
            inner = item.get("resource")
            text, more = read_contents([inner])
            parts.append(text)
            pictures += more
        elif kind == "resource_link":
            about = item.get("title") or item.get("name") or item.get("description") or ""
            parts.append(f"{about}: {item.get('uri')}" if about else str(item.get("uri")))
        else:
            parts.append(json.dumps(item, ensure_ascii=False)[:400])
    body = "\n".join(part for part in parts if part).strip()
    if not body and result.get("structuredContent") is not None:
        # The same in a form for programs. Some servers give only this.
        body = json.dumps(result["structuredContent"], ensure_ascii=False, indent=1)
    body = body or "(empty result)"
    return ("ERROR: " + body) if result.get("isError") else body, pictures


def read_contents(contents: Any) -> tuple[str, list[str]]:
    """The same for what a resource holds."""
    parts: list[str] = []
    pictures: list[str] = []
    for one in contents if isinstance(contents, list) else []:
        if isinstance(one, dict):
            parts.append(
                str(one["text"])
                if isinstance(one.get("text"), str)
                else _file(one, one.get("blob"), pictures)
            )
    return "\n".join(part for part in parts if part).strip(), pictures


def _file(item: dict, data: Any, pictures: list[str]) -> str:
    kind = str(item.get("mimeType") or "").split(";")[0].lower()
    if kind in _PICTURES and isinstance(data, str) and data:
        pictures.append(data)
        return PICTURE_HERE
    size = f", {fmt_bytes(len(data) * 3 // 4)}" if isinstance(data, str) else ""
    return f"(a file that can't be shown here: {item.get('uri') or kind or 'unknown'}{size})"
