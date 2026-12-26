"""Every version of a question and its reply, kept in the chat.

Edit and Regenerate start again from one of the person's messages. What stood there used to be gone,
and later one earlier version was kept until the next message was sent: the better reply of three was
lost all the same. Now a version is one message of the person's *and everything that came after it*,
so going back to one brings back the conversation it led to, and nothing has to be asked first.

They live on the message whose place they share, under ``_versions``::

    {"at": 1, "others": [[…], […]]}

*others* holds every version but the one that is in the chat, oldest first, and *at* is that one's
place among them. ``_left`` on the first message of the others says in which order they were left. A
message inside a version can have versions of its own, so the whole is a tree that never has to be
walked: only what is in the chat is shown, searched, counted or sent to a model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

KEY = "_versions"
LEFT = "_left"


def _all(messages: list[dict], at: int) -> tuple[list[list[dict]], int]:
    """Every version of the message at *at*, oldest first, and which of them is in the chat, noted
    as the last one that was left."""
    first = messages[at]
    kept = first.get(KEY) or {}
    others = [v for v in kept.get("others") or [] if v]
    now = min(max(int(kept.get("at") or 0), 0), len(others))
    left = 1 + max((int(v[0].get(LEFT) or 0) for v in others), default=0)
    shown = [{**{k: v for k, v in first.items() if k != KEY}, LEFT: left}, *messages[at + 1 :]]
    return [*others[:now], shown, *others[now:]], now


def _with(versions: list[list[dict]], now: int) -> list[dict]:
    """Version *now*, holding the others."""
    first = {k: v for k, v in versions[now][0].items() if k != LEFT}
    others = versions[:now] + versions[now + 1 :]
    return [{**first, KEY: {"at": now, "others": others}}, *versions[now][1:]]


def keep(removed: list[dict], messages: list[dict], at: int) -> list[dict]:
    """The chat after an edit or a regenerate: the message at *at* took the place of the first of
    *removed*, and holds that one and all that came after it.

    The new version comes last, whichever one it was made from.
    """
    versions, _ = _all(removed, 0)
    versions.append(messages[at:])
    return messages[:at] + _with(versions, len(versions) - 1)


def show(messages: list[dict], at: int, version: int) -> list[dict] | None:
    """The chat with another version of the message at *at* in it, or None if there is none."""
    versions, _ = _all(messages, at)
    if not 0 <= version < len(versions):
        return None
    return messages[:at] + _with(versions, version)


def every(messages: list[dict]) -> Iterator[list[dict]]:
    """What is in the chat, and each version that isn't, as the lists they are kept in."""
    yield messages
    for message in messages:
        for version in (message.get(KEY) or {}).get("others") or []:
            yield from every(version)


def reveal(messages: list[dict], holds: Callable[[dict], bool]) -> list[dict] | None:
    """The chat with the version in it that has a message which *holds* says yes to. None if there
    is no such version."""
    if any(map(holds, messages)):
        return messages
    for at, message in enumerate(messages):
        if message.get(KEY):
            versions, now = _all(messages, at)
            for n, version in enumerate(versions):
                if n != now and any(holds(m) for part in every(version) for m in part):
                    return reveal(messages[:at] + _with(versions, n), holds)
    return None


def places(message: dict, text_of: Callable[[dict], str]) -> dict[str, Any]:
    """What the page needs for its arrows, `{}` when there is only one version.

    A question that was asked again as it was differs in its *reply*, and the arrows belong under
    that. One that was worded differently differs in the *question*. Each answer is the version's
    number, how many there are, and which one each arrow leads to: ``{"n", "of", "back", "on"}``.
    """
    kept = message.get(KEY) or {}
    if not kept.get("others"):
        return {}
    versions, now = _all([message], 0)
    texts = [text_of(v[0]) for v in versions]
    out: dict[str, Any] = {}
    same = [i for i, text in enumerate(texts) if text == texts[now]]
    if len(same) > 1:
        n = same.index(now)
        out["reply"] = _place(n, same)
    questions = list(dict.fromkeys(texts))
    if len(questions) > 1:
        # An arrow under the question leads to where that wording was left: the chat may have gone
        # on from its first reply and not from its last.
        left = [(int(v[0].get(LEFT) or 0), i) for i, v in enumerate(versions)]
        places = [max(n for n in left if texts[n[1]] == q)[1] for q in questions]
        out["question"] = _place(questions.index(texts[now]), places)
    return out


def _place(n: int, versions: list[int]) -> dict[str, Any]:
    return {
        "n": n + 1,
        "of": len(versions),
        "back": versions[n - 1] if n else None,
        "on": versions[n + 1] if n + 1 < len(versions) else None,
    }
