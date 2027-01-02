"""Tools that a local model is only told about, until the chat needs them.

A model on this computer reads every definition before its first word. With all groups switched on
that was 15,500 tokens of tools for "Hey", and two to four minutes on a laptop (Jan 2027). So it
gets the ones that everyday requests take, and a line for each of the other groups.

A group comes in, with its definitions like any other, when a message asks for it by one of the
words below, or when the model looks for it with `tool_search`. It stays for the rest of the chat.
The definitions stand before the chat, so a local model reads everything again for that, but only in
a chat that needs it, and only once. Two ways without that were tried with a real small model (Qwen3
4B), and it went wrong every time: one tool that calls the others, and a list of them behind the
message. It took whatever stood among its definitions instead, and added a second appointment to
move the first one.

Which groups are in follows from the chat itself, so a chat that is opened again or a message that
is edited needs nothing of its own. A model in the cloud gets all of them as before. Its servers
read them in a second, and keep them.
"""

from __future__ import annotations

import functools
import re

from .tool_labels import GROUP_LABELS

# What people ask for in an ordinary chat.
_ALWAYS = frozenset(
    "files web shell memory reminders interaction system widgets images mcp".split()
)
# In a repository the work is most likely on its code, and it would only come in a little later.
_IN_A_PROJECT = frozenset({"coding", "git", "planning"})
# Single ones that are given all the same. These have a look-alike in the groups above: a model that
# saw the reminder tools and only read of a calendar made a reminder out of an appointment, and a
# memory out of a goal. All that is done with one thing has to be there, see "move" above.
_LOOK_ALIKES = frozenset(
    "calendar_event_add calendar_event_list calendar_event_update calendar_event_delete "
    "goal_create goal_list goal_update note_write note_search".split()
)
# And a command in the background is asked about with these.
_IN_FULL = _LOOK_ALIKES | {"task_status", "task_wait", "task_stop"}

# The words with which a message asks for a group. They should be rare in other talk, since each
# first one costs a local model a second reading. In other languages there is `tool_search`.
_ASKS_FOR = {
    group: re.compile(rf"\b(?:{words})\b", re.IGNORECASE)
    for group, words in {
        "life": r"inbox|mailbox|my (?:e-?)?mails?|deadlines?|routines?|briefing"
        r"|every (?:day|morning|evening|week|month) at|connect my calendar",
        "browser": r"chrome|(?:my|the|in) browser|(?:open|browser|my) tabs?",
        "github": r"github|pull requests?|(?:my|the|this) (?:repo|repository)",
        "notes": r"my notes?|(?:the|that|this) note|(?:last|earlier|previous|other) "
        r"(?:chats?|conversations?)|we (?:talked|spoke|discussed)|did we talk",
        "coding": r"notebooks?|ipynb",
        "workspace": r"worktrees?|copy of (?:the|this|my) project",
        "subagent": r"helpers?|sub-?agents?|in the background",
        "teams": r"teammates?",
        "tasks": r"task list|persistent tasks?",
        "planning": r"checklists?|plan mode|plan first|make a plan",
    }.items()
}


def groups(given: set[str], idle: set[str], project: bool, planning: bool = False) -> set[str]:
    """Which of the groups that a model would be *given* it is only told about, in a chat that has
    asked for none. *planning*: in plan mode, which it leaves with a tool."""
    from .tools import TOOL_GROUPS

    if "system" not in given:
        return set()  # without tool_search there is no way to them
    kept = _ALWAYS | (_IN_A_PROJECT if project else frozenset({"planning"} if planning else ()))
    return {name for name in given - kept if not idle.issuperset(TOOL_GROUPS.get(name, ()))}


def tools(held: set[str]) -> set[str]:
    """The tools of these groups that the model isn't given."""
    from .tools import TOOL_GROUPS

    return {name for group in held for name in TOOL_GROUPS[group]} - _IN_FULL


def asked_for(messages: list[dict]) -> set[str]:
    """The groups that this chat has asked for."""
    found: set[str] = set()
    for message in messages:
        role = message.get("role")
        shown = message.get("_display_content")
        text = shown if isinstance(shown, str) else message.get("content")
        if role == "assistant":
            # A tool that it called without having been given it.
            for call in message.get("tool_calls") or message.get("_text_calls") or ():
                found |= _groups_of(str((call.get("function") or {}).get("name") or ""))
        elif not isinstance(text, str):
            continue
        elif role == "tool" or text.startswith("Tool result for "):
            if message.get("name") == "tool_search" or text.startswith("Tool result for tool_s"):
                found |= _shown_in(text)
        elif role == "user":
            found |= _asked_in(text[:4000])
    return found


@functools.lru_cache(maxsize=2048)
def _asked_in(text: str) -> frozenset[str]:
    return frozenset(group for group, words in _ASKS_FOR.items() if words.search(text))


@functools.lru_cache(maxsize=256)
def _shown_in(text: str) -> frozenset[str]:
    """The groups of the tools that an answer of `tool_search` is about."""
    names = re.findall(r"(?m)^([a-z_]+)\(", text)
    return frozenset().union(*map(_groups_of, names))


def _groups_of(name: str) -> frozenset[str]:
    from .tools import TOOL_GROUPS

    if name in _IN_FULL:
        return frozenset()
    return frozenset(group for group, names in TOOL_GROUPS.items() if name in names)


def in_the_prompt(held: set[str]) -> str:
    """What the instructions say about them."""
    from .tools import TOOL_GROUPS

    lines = "\n".join(
        f"  {name}: {GROUP_LABELS.get(name, (name, ''))[1]}" for name in TOOL_GROUPS if name in held
    )
    return (
        "- **More tools**: you can do these as well, their tools are just not in your list yet.\n"
        "  When a request needs one, call tool_search with the word in front, and they are. Do\n"
        "  that on your own, and never say you can't do one of these:\n"
        f"{lines}"
    )
