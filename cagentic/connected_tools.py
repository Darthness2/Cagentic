"""The tools of connected services, handed to the model like Cagentic's own.

A model used to get two general tools for all of them: one that lists what a service can do, and one
that calls it. So "what's in my Notion?" took a detour that large models made and small ones got lost
on. Now it gets `notion_search` with what that takes, next to `read_file`.

A call by such a name becomes an `mcp_call` right away (`QueryEngine._by_its_server`): the rules, the
question, the step on the page and the saved chat know one kind of call to a service. In what the
model reads of the chat it goes back to the name it was given (`as_called`), or it would copy the
other way of calling from its own past.

There is a price. Every definition is read with every chat, and a service can have a hundred tools
that explain themselves for pages. So they share what there is room for: first the explanations get
shorter, then the tools that don't fit are only named, and `mcp_list_tools` has the rest. What comes
out depends on nothing but the tools and the room, since a local model reads everything again when a
word of it changes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, NamedTuple

from .mcp_text import defined, one_line, own_name

# How long the explanation of a tool and of each thing it takes may be, the roomiest first.
_LENGTHS = ((1500, 300), (600, 160), (240, 80), (120, 0))
_DEEP = 4
_TYPES = frozenset({"string", "number", "integer", "boolean", "array", "object", "null"})

# Needed only for a service whose tools the model wasn't given.
GENERAL = frozenset({"mcp_list_servers", "mcp_list_tools", "mcp_call"})
PROMPTS = frozenset({"mcp_list_prompts", "mcp_get_prompt"})
RESOURCES = frozenset({"mcp_list_resources", "mcp_read_resource"})


class Offer(NamedTuple):
    schemas: list[dict]
    names: dict[str, tuple[str, str]]  # what each one is called here: its server and its name there
    complete: bool  # every tool of every service is among them


NOTHING = Offer([], {}, False)


def room(window: int, local: bool) -> int:
    """How many tokens the definitions may take. A local model reads them at its own pace."""
    if not local:
        return 12_000 if not window else min(12_000, window // 8)
    return min(4_000, window * 15 // 100) if window else 4_000


def offer(manager: Any, servers: list[str], tokens: int) -> Offer:
    """The tools of these servers as definitions, as far as they are known and there is room."""
    from .services.compact import approx_schema_tokens

    if manager is None or not servers:
        return NOTHING
    known = {name: manager.tools_known(name) for name in servers}
    every = [(name, tool) for name, tools in known.items() for tool in tools if tool.get("name")]
    unknown = any(not tools for tools in known.values())
    for about, each in _LENGTHS:
        schemas, names = _definitions(every, about, each)
        if approx_schema_tokens(schemas) <= tokens:
            return Offer(schemas, names, not unknown and len(names) == len(every))
    # In turns, or the first service takes all of it.
    queues = [[(name, tool) for tool in tools if tool.get("name")] for name, tools in known.items()]
    left, chosen = tokens, []
    for turn in range(max(map(len, queues), default=0)):
        for queue in queues:
            if turn < len(queue):
                cost = approx_schema_tokens(_definitions([queue[turn]], *_LENGTHS[-1])[0])
                if cost <= left:
                    left -= cost
                    chosen.append(queue[turn])
    chosen.sort(key=lambda one: servers.index(one[0]))  # each service's tools stay together
    return Offer(*_definitions(chosen, *_LENGTHS[-1]), False)


def _definitions(
    tools: list[tuple[str, dict]], about: int, each: int
) -> tuple[list[dict], dict[str, tuple[str, str]]]:
    from .tools import is_builtin

    schemas: list[dict] = []
    names: dict[str, tuple[str, str]] = {}
    for server, tool in tools:
        name = own_name(server, str(tool["name"]))
        if name in names or is_builtin(name):
            continue  # it can still be called through mcp_call
        names[name] = server, str(tool["name"])
        takes = tool.get("inputSchema")
        takes = takes if isinstance(takes, dict) else {}
        function = {
            "name": name,
            "description": one_line(tool.get("description") or tool.get("title"), about)
            or f"{tool['name']} in {server}",
            "parameters": _object(takes, takes, _DEEP, each),
        }
        schemas.append({"type": "function", "function": function})
    return schemas, names


def _object(spec: dict, root: dict, deep: int, each: int) -> dict:
    """An object, in the few words of JSON schema that every provider and every engine takes.

    Ollama refuses the whole request over a property that is just `true`, Anthropic over an `anyOf`
    at the top, and a chat with such a tool in it got no answer at all.
    """
    takes = spec.get("properties")
    takes = takes if isinstance(takes, dict) else {}
    out: dict[str, Any] = {
        "type": "object",
        "properties": {str(k): _plain(one, root, deep - 1, each) for k, one in takes.items()},
    }
    needs = spec.get("required")
    if isinstance(needs, list) and (needs := [one for one in needs if one in takes]):
        out["required"] = needs
    return out


def _plain(spec: Any, root: dict, deep: int, each: int) -> dict:
    said = one_line(spec.get("description"), each) if isinstance(spec, dict) and each else ""
    about = {"description": said} if said else {}
    for _ in range(5):  # one that stands for another one, which may again
        if isinstance(spec, dict) and isinstance(spec.get("$ref"), str):
            spec = defined(spec["$ref"], root)
    if not isinstance(spec, dict) or "$ref" in spec:
        return {"type": "string", **about}
    if not said and each and (said := one_line(spec.get("description"), each)):
        about = {"description": said}
    if "const" in spec:
        spec = {"type": spec.get("type"), "enum": [spec["const"]]}
    either = spec.get("anyOf") or spec.get("oneOf")
    if isinstance(either, list) and (real := [one for one in either if _is_something(one, root)]):
        constants = [one.get("const") for one in real if isinstance(one, dict)]
        if all(isinstance(one, str) for one in constants) and len(constants) == len(real):
            return {"type": "string", "enum": constants, **about}
        # Or nothing at all, which a model says by leaving it out. Of several shapes the first: a
        # call in another one that the server takes goes through all the same.
        return {**_plain(real[0], root, deep, each), **about}
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((one for one in kind if one != "null"), None)
    if not isinstance(kind, str) or kind not in _TYPES:
        kind = "object" if "properties" in spec else "array" if "items" in spec else "string"
    out: dict[str, Any] = {"type": kind, **about}
    choices = spec.get("enum")
    if isinstance(choices, list) and kind == "string":
        if texts := [one for one in choices if isinstance(one, str)][:40]:
            out["enum"] = texts
    if kind == "array":
        out["items"] = (
            _plain(spec.get("items"), root, deep - 1, each) if deep > 0 else {"type": "object"}
        )
    if kind == "object" and deep > 0 and isinstance(spec.get("properties"), dict):
        out = {**_object(spec, root, deep, each), **about}
    return out


def _is_something(spec: Any, root: dict) -> bool:
    if isinstance(spec, dict) and isinstance(spec.get("$ref"), str):
        spec = defined(spec["$ref"], root)
    return isinstance(spec, dict) and spec.get("type") != "null"


def as_called(messages: list[dict], names: dict[str, tuple[str, str]]) -> list[dict]:
    """The chat with each call to a service under the name the model knows it by. On copies."""
    if not names:
        return messages
    here = {there: name for name, there in names.items()}

    def own(function: dict) -> dict | None:
        args = function.get("arguments")
        as_text = False
        if function.get("name") == "mcp_call" and isinstance(args, str):
            as_text = True
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if function.get("name") != "mcp_call" or not isinstance(args, dict):
            return None
        name = here.get((str(args.get("server")), str(args.get("tool"))))
        given = args.get("arguments") or {}
        if name is None or not isinstance(given, dict):
            return None
        given = json.dumps(given, ensure_ascii=False) if as_text else given
        return {**function, "name": name, "arguments": given}

    return renamed(messages, own)


def renamed(messages: list[dict], change: Callable[[dict], dict | None]) -> list[dict]:
    """The chat with the function of each call as *change* has it (None: as it is), and its result
    under the same name. On copies."""
    out = []
    by_id: dict[str, str] = {}
    waiting: list[tuple[str, str]] = []  # the calls the next results belong to: before, and now
    for message in messages:
        if calls := message.get("tool_calls"):
            told, waiting = [], []
            for call in calls:
                before = call.get("function") or {}
                now = change(before)
                if now and call.get("id"):
                    by_id[call["id"]] = now["name"]
                told.append({**call, "function": now} if now else call)
                waiting.append((before.get("name", ""), (now or before).get("name", "")))
            message = {**message, "tool_calls": told}
        elif message.get("role") == "tool":
            before_name, name = waiting.pop(0) if waiting else ("", "")
            if known := by_id.get(str(message.get("tool_call_id"))):
                message = {**message, "name": known} if message.get("name") else message
            elif before_name != name and message.get("name") == before_name:
                message = {**message, "name": name}
        out.append(message)
    return out
