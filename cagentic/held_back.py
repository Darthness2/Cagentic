"""Tools that a local model is only told about, until it needs one.

A model on this computer reads every definition before its first word. With all groups switched on
that was 15,500 tokens of tools for "Hey", and two to four minutes on a laptop (Jan 2027). So it
gets the ones that everyday requests take, and a line for each of the other groups. `tool_search`
shows it what is in one, and `use_tool` calls it.

They don't join the definitions once they were asked for, as would be natural: those stand before
the chat, and a local model reads everything behind a change again. Calling them by their own name
isn't left to the model either, because some engines only pass on names that they were given.

To everything else there is no `use_tool`. A call through it becomes the call it stands for before
anything looks at it (`QueryEngine._by_its_server`): the rules, the question, the step on the page
and the saved chat know that one.

A model in the cloud gets all of them as before. Its servers read them in a second, and keep them.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .tool_labels import GROUP_LABELS

NAME = "use_tool"

# What people ask for in an ordinary chat.
_ALWAYS = frozenset(
    "files web shell memory reminders interaction system widgets images mcp".split()
)
# One of each that has a look-alike among those. A small model (Qwen3 4B) that saw the reminder tools
# and only read of a calendar made a reminder out of an appointment, and a memory out of a goal.
# Saying that this is no replacement didn't help; seeing the right tool does.
_LOOK_ALIKES = frozenset({"calendar_event_add", "calendar_event_list", "goal_create", "note_write"})
# A command in the background is asked about with these, and it can be started.
_IN_FULL = _LOOK_ALIKES | {"task_status", "task_wait", "task_stop"}
# In a repository the work is most likely on its code, and looking these up would only take time.
_IN_A_PROJECT = frozenset({"coding", "git", "planning"})


def groups(given: set[str], idle: set[str], project: bool, planning: bool = False) -> set[str]:
    """Which of the groups that a model would be *given* it is only told about. *planning*: in plan
    mode, which it leaves with a tool."""
    from .tools import TOOL_GROUPS

    if "system" not in given:
        return set()  # without tool_search there is no way to them
    kept = _ALWAYS | (_IN_A_PROJECT if project else frozenset({"planning"} if planning else ()))
    return {name for name in given - kept if not idle.issuperset(TOOL_GROUPS.get(name, ()))}


def tools(held: set[str]) -> set[str]:
    """The tools of these groups that the model isn't given."""
    from .tools import TOOL_GROUPS

    return {name for group in held for name in TOOL_GROUPS[group]} - _IN_FULL


def in_the_prompt(held: set[str]) -> str:
    """What the instructions say about them."""
    from .tools import TOOL_GROUPS

    lines = "\n".join(
        f"  {name}: {GROUP_LABELS.get(name, (name, ''))[1]}" for name in TOOL_GROUPS if name in held
    )
    return (
        "- **More tools**: you have these as well, they are just not listed in full. When a\n"
        "  request needs one, call tool_search with what you want to do in a few English words,\n"
        "  or with the word in front for all of its tools. Then call the one that fits with\n"
        "  use_tool. Do that on your own, and never say you can't do one of these:\n"
        f"{lines}"
    )


# The words by which a message asks for one of them. Small models don't look for a tool they only read
# about: Qwen3 4B added a second appointment to move one, and said that it can't see Chrome's tabs.
# So the tools come with such a message, at its end, where nothing else has to be read again. In
# other languages, or said in another way, there is still tool_search.
_ASKS_FOR = {
    group: re.compile(rf"\b(?:{words})\b", re.IGNORECASE)
    for group, words in {
        "life": r"calendars?|appointments?|meetings?|events?|schedules?|agenda|goals?|deadlines?"
        r"|routines?|inbox|mailbox|e-?mails?|briefing|every (?:day|morning|evening|week|month)",
        "browser": r"chrome|browsers?|tabs?",
        "github": r"github|repos?|repository|repositories|pull requests?",
        "notes": r"notes?|(?:last|earlier|previous|other) (?:chats?|conversations?)"
        r"|we (?:talked|spoke|discussed)",
        "coding": r"notebooks?|ipynb|syntax",
        "workspace": r"worktrees?|copy of (?:the|this|my) project",
        "subagent": r"helpers?|sub-?agents?|in the background",
        "teams": r"teammates?|teams?",
        "tasks": r"tasks?",
        "planning": r"checklists?|plan mode|plan first|plan before",
    }.items()
}
_AT_ONCE = 8


def with_message(text: str, held: set[str], seen: str) -> str:
    """The tools that *text* asks for, to go behind it; "" for none. *seen* is what the model has of
    the chat, where they may be already."""
    from .tools import TOOL_GROUPS, best_tools, in_full

    lines: list[str] = []
    for group in TOOL_GROUPS:
        asks = _ASKS_FOR.get(group)
        if group not in held or asks is None or not asks.search(text):
            continue
        names = [name for name in TOOL_GROUPS[group] if name not in _IN_FULL]
        if len(names) > _AT_ONCE:
            names = best_tools(text, names, _AT_ONCE) or names[:_AT_ONCE]
            # To change or delete one of something takes its id, and that is in the list of them.
            lists = [f"{name.rpartition('_')[0]}_list" for name in names]
            names += [n for n in TOOL_GROUPS[group] if n in lists and n not in {*names, *_IN_FULL}]
        lines += [in_full(name) for name in names if f"\n{name}(" not in seen]
    if not lines:
        return ""
    return (
        "\n\n[Added by Cagentic, not by the user. You have these tools as well. If one fits, call it "
        "with use_tool, its name and its arguments (? can be left out):\n"
        + "\n".join(lines)
        + "\n]"
    )


def meant(function: dict) -> None:
    """Make a call through `use_tool` the call that it stands for, in place."""
    args = function.get("arguments")
    if function.get("name") != NAME or not isinstance(args, dict):
        return
    name = args.get("name")
    if not isinstance(name, str) or not name.strip() or name.strip() == NAME:
        return  # its answer says how it is meant
    inner = args.get("arguments")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except ValueError:
            return
    if inner is None:
        # Small models put them beside the name instead.
        inner = {key: value for key, value in args.items() if key not in ("name", "arguments")}
    if isinstance(inner, dict):
        function["name"], function["arguments"] = name.strip(), inner


def through(function: dict, names: set[str]) -> dict | None:
    """The other way round, for what the model reads of the chat: None if it isn't one of *names*."""
    if function.get("name") not in names:
        return None
    args: Any = function.get("arguments") or {}
    as_text = isinstance(args, str)
    if as_text:
        try:
            args = json.loads(args)
        except ValueError:
            return None
    args = {"name": function["name"], "arguments": args}
    given = json.dumps(args, ensure_ascii=False) if as_text else args
    return {**function, "name": NAME, "arguments": given}
