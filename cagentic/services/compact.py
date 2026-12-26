"""How a long chat is kept within what a model can read.

The chat itself is never shortened. `engine.messages` holds everything that was said, as it was
said, and that is what gets saved and shown. What the model is sent is a view of it:

    [system prompt]
    [older messages]                        kept and shown, not sent
    [<<COMPACT_SUMMARY>> …] (role system)   sent in place of everything above it
    [recent messages]                       sent; long ones through a shorter `_sent` text

This used to replace the older messages with the summary, so a chat opened again the next day
began in the middle: the first half was gone from the disk, not just from the model's view.
Because nothing is lost now, going back to a model with more room also gives it the older
messages back (`forget_small_window`).

`manage_context()` is the entry point. It does nothing while the chat fits. When it doesn't, it
goes from what is missed least to what is missed most:

    1. tool output the model has already read, oldest first
    2. older turns, replaced by one summary
    3. the middle of texts too long to be read in one go (a pasted log, a huge tool result)
    4. earlier steps of the request it is working on

It frees about half of the room at once. A local model re-reads everything after the first
change, so a little trimming before every message would cost far more time than it saves. Two
things may take more than that, up to all the window can hold: what the model has yet to read,
and its last answer, because the next message is usually about that ("make it shorter").
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

# Written by versions before Dec 25 2026 to separate the summary from what follows. The summary
# itself is the boundary now, but a chat that is open while the app updates may still hold one.
BOUNDARY_MARKER = "<<COMPACT_BOUNDARY>>"
SUMMARY_MARKER = "<<COMPACT_SUMMARY>>"

_log = logging.getLogger(__name__)

# A single inlined base64 image (e.g. a browser screenshot) costs the model a
# fixed-ish chunk of context regardless of the raw byte length, which itself
# is enormous and would otherwise dominate a char/4 estimate. Charge a flat
# per-image cost so the estimator reflects real context pressure without
# being dominated by base64 noise.
_IMAGE_TOKEN_COST = 1000

# User-role messages the app writes for the model; they don't start a turn. Matched by all of
# their fixed opening: a message a person began with "STOP." or "You called" used to vanish from
# the chat when it was reopened.
_RESULT_RX = re.compile(r"Tool result for \S+:")
_APP_WRITTEN_RX = re.compile(
    r"Tool result for \S+:|\[(?:background|skill)\] |STOP\. (?:You have called |Tool outputs are )"
    r"|You called \S+ with the same arguments |\[older context, compacted\]"
)

# What is left of a tool result the model has already worked with: enough to remember what it
# was, and to know whether to call the tool again.
_READ_RESULT_TOKENS = 150
# Cutting a text shorter than this saves too little to be worth a re-read.
_MIN_TEXT_TOKENS = 200
# From this many steps in one request, the shortened results alone fill the room again and
# again; summing up the older steps frees it for good.
_MANY_STEPS = 12

SUMMARY_INTRO = "[The earlier part of this chat, shortened so it fits. The chat goes on below.]"
SUMMARY_OUTRO = "[End of the earlier part.]"


@dataclass
class CompactReport:
    triggered: bool
    before: int
    after: int
    strategy: str
    summary_added: bool = False
    # The newest message was itself too long and had its middle left out.
    request_cut: bool = False


# --------- estimates -----------------------------------------------------


def text_tokens(text: str) -> int:
    """A text's size in tokens, near enough: a quarter of its UTF-8 bytes.

    Bytes rather than characters. One Chinese or Japanese character is most of a token, so a
    quarter of the characters said 5k for a chat that was really 15k, and it overflowed with
    the meter at 40%.
    """
    if text.isascii():
        return len(text) // 4
    return len(text.encode("utf-8", "surrogatepass")) // 4


def _json_tokens(value: object) -> int:
    try:
        return text_tokens(json.dumps(value, default=str, ensure_ascii=False))
    except (TypeError, ValueError):
        return text_tokens(str(value))


def _image_tokens(images: object) -> int:
    if not images:
        return 0
    try:
        return _IMAGE_TOKEN_COST * len(images)  # type: ignore[arg-type]
    except TypeError:
        return _IMAGE_TOKEN_COST


def _message_tokens(m: dict) -> int:
    """One message as it is sent: its text, its tool calls and its images. The naive count of
    the text alone missed the last two, so compaction started too late."""
    total = text_tokens(sent_text(m))
    if m.get("tool_calls"):
        total += _json_tokens(m["tool_calls"])
    return total + _image_tokens(sent_images(m))


def approx_tokens(messages: list[dict]) -> int:
    """Estimate the token cost of a list of messages, all of them sent."""
    total = sum(_message_tokens(m) for m in messages)
    # Reasoning goes back to the model only while it works on the same request
    # (engine.normalize_messages_for_api), so older reasoning costs nothing.
    for m in reversed(messages):
        if m.get("role") == "user":
            break
        total += text_tokens(sent_thinking(m))
    return total


def approx_schema_tokens(schemas: object) -> int:
    """Estimate what the tool definitions cost on the wire.

    They ride along with every single request, so leaving them out of the budget
    undercounts it by however many tools are enabled. With a couple of dozen
    tools that is thousands of tokens — enough that compaction never fires and
    the model rejects the request outright, which reads to the user as a
    connection failure rather than a full context.
    """
    return _json_tokens(schemas) if schemas else 0


# --------- the model's view ----------------------------------------------


# A message that had to be shortened for the model says how in `_sent`: its shorter `content`,
# `images` or `thinking` set to False when those are left out, and the `room` it was cut for.
# The message itself stays as it was, for the person.


def _sent(m: dict) -> dict:
    sent = m.get("_sent")
    return sent if isinstance(sent, dict) else {}


def sent_text(m: dict) -> str:
    """What the model gets of a message: its content, unless that had to be shortened."""
    if is_summary(m):
        body = str(m.get("content") or "").replace(SUMMARY_MARKER, "").strip()
        return f"{SUMMARY_INTRO}\n{body}\n{SUMMARY_OUTRO}"
    shorter = _sent(m).get("content")
    return shorter if isinstance(shorter, str) else str(m.get("content") or "")


def sent_images(m: dict) -> list:
    return [] if _sent(m).get("images") is False else m.get("images") or []


def sent_thinking(m: dict) -> str:
    return "" if _sent(m).get("thinking") is False else str(m.get("thinking") or "")


def is_summary(m: dict) -> bool:
    return m.get("role") == "system" and SUMMARY_MARKER in str(m.get("content") or "")


def _is_boundary(m: dict) -> bool:
    return m.get("role") == "system" and BOUNDARY_MARKER in str(m.get("content") or "")


def _has_prompt(messages: list[dict]) -> bool:
    return bool(
        messages
        and messages[0].get("role") == "system"
        and not is_summary(messages[0])
        and not _is_boundary(messages[0])
    )


def _view_start(messages: list[dict]) -> int:
    """Where the part the model still sees begins: at the last summary, if there is one."""
    for i in range(len(messages) - 1, -1, -1):
        if is_summary(messages[i]):
            return i
    return 1 if _has_prompt(messages) else 0


def view(messages: list[dict], model: str = "") -> list[dict]:
    """The stored messages the model is still sent: the system prompt, the last summary and
    everything after it, without what the service of *model* won't take."""
    head = messages[:1] if _has_prompt(messages) else []
    start = _view_start(messages)
    out = _declined(messages, model) if model else set()
    rest = enumerate(messages[start:], start)
    return head + [m for i, m in rest if i not in out and not _is_boundary(m)]


def _declined(messages: list[dict], model: str = "") -> set[int]:
    """Where the messages are that the safety check of *model* stopped, or of any model.

    Such a check reads the whole chat, so one message it stopped would stop every later one as
    well. What goes is the last step of that turn: what the person asked, or the tool call whose
    result it didn't like. All that stands before it had been let through.
    """
    out: set[int] = set()
    for i in range(len(messages) - 1, -1, -1):
        ending = messages[i].get("ending")
        by = ending.get("declined") if isinstance(ending, dict) else None
        # Another model's older one may be what this one has just stumbled over.
        if not by or (model and by != model and not out):
            continue
        out.add(i)
        for k in range(i - 1, -1, -1):
            m = messages[k]
            answer = m.get("role") == "assistant" and k == i - 1
            if answer or is_summary(m) or (k == 0 and _has_prompt(messages)):
                break
            out.add(k)
            if m.get("role") == "assistant" or is_turn_start(m):
                break
    return out


def is_turn_start(m: dict) -> bool:
    """Whether a person wrote this message, rather than the app for the model.

    One with an `_id` was sent by a person, whatever it begins with.
    """
    if m.get("role") != "user":
        return False
    content = str(m.get("content") or "").strip()
    return bool(content) and (bool(m.get("_id")) or not _APP_WRITTEN_RX.match(content))


def summarised_turn(messages: list[dict]) -> int | None:
    """Which of the person's messages the model's own view begins at, or None if it still reads
    the whole chat.

    Counted in the person's messages, because that is how the page numbers them. When the model
    is so deep into one request that part of that request had to be summed up as well, it is
    that request's message.
    """
    start = _view_start(messages)
    if start >= len(messages) or not is_summary(messages[start]):
        return None
    before = sum(1 for m in messages[:start] if is_turn_start(m))
    following = next((m for m in messages[start + 1 :] if not _is_boundary(m)), None)
    if following is not None and is_turn_start(following):
        return before
    return max(0, before - 1)


# --------- shortening ----------------------------------------------------


def cut_middle(text: str, tokens: int, note: str) -> str:
    """Keep the beginning and the end of *text*, about *tokens* of it.

    Both ends, because a question stands above or below what was pasted, and the error in a log
    is at its end.
    """
    size = text_tokens(text)
    if size <= tokens:
        return text
    keep = max(40, len(text) * max(1, tokens) // max(1, size))
    head, tail = text[: keep // 2], text[-(keep - keep // 2) :]
    # Whole lines read better than half ones, when there is a line break nearby.
    cut = head.rfind("\n", len(head) * 3 // 4)
    if cut > 0:
        head = head[:cut]
    cut = tail.find("\n", 0, len(tail) // 4)
    if cut >= 0:
        tail = tail[cut + 1 :]
    left_out = len(text) - len(head) - len(tail)
    return f"{head}\n\n[… {left_out:,} characters left out here: {note} …]\n\n{tail}"


def _shorten(m: dict, tokens: int, note: str, room: int) -> None:
    text = cut_middle(str(m.get("content") or ""), tokens, note)
    m["_sent"] = {**_sent(m), "content": text, "room": room}


def _fair_share(sizes: list[int], total: int) -> int:
    """The cap that makes *sizes* fit *total* while leaving every small one whole."""
    left = max(0, total)
    for i, size in enumerate(sorted(sizes)):
        share = left // (len(sizes) - i)
        if size > share:
            return share
        left -= size
    return max(sizes, default=0)


def is_result(m: dict) -> bool:
    """A tool's output, in either protocol."""
    return m.get("role") == "tool" or (
        m.get("role") == "user" and bool(_RESULT_RX.match(str(m.get("content") or "")))
    )


_READ_NOTE = "you have read this already; call the tool again if you need it"
_RESULT_NOTE = "the result is longer than you can read at once; ask for a smaller part of it"
_TEXT_NOTE = "the text is longer than you can read at once; read_file shows any line of a file"


# --------- the summary ---------------------------------------------------


def _one_line(text: str, tokens: int) -> str:
    """*text* on one line, cut to about *tokens*. A long one keeps its end as well: that is
    where a reply says what it concluded."""
    flat = " ".join(text.split())
    size = text_tokens(flat)
    if size <= tokens:
        return flat
    keep = max(16, len(flat) * tokens // max(1, size))
    if keep < 240:
        return flat[:keep].rstrip() + "…"
    return flat[: keep * 2 // 3].rstrip() + " … " + flat[-(keep // 3) :].lstrip()


def _called(call: dict) -> str:
    """One tool call in a few words: its name and the first thing it was given."""
    fn = call.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    values = list(args.values()) if isinstance(args, dict) else []
    first = next((v for v in values if isinstance(v, str) and v.strip()), "")
    return f"{fn.get('name') or '?'}({_one_line(first, 25)})"


def digest(messages: list[dict], tokens: int) -> str:
    """The older messages as a list, within *tokens*. Used when no model writes the summary.

    Short messages stay whole and long ones share what is left, so a chat of one-line
    questions is remembered nearly word for word.
    """
    said: list[tuple[str, str]] = []
    waiting: list[int] = []  # calls in `said` whose result is still to come
    for m in messages:
        content = str(m.get("content") or "").strip()
        if is_summary(m):
            said.append(("Before that", content.replace(SUMMARY_MARKER, "").strip()))
        elif m.get("role") == "assistant":
            if content:
                said.append(("You", content))
            waiting = []
            for call in m.get("tool_calls") or []:
                waiting.append(len(said))
                said.append(("", f"You used {_called(call)}"))
        elif is_result(m) and waiting:
            at = waiting.pop(0)
            said[at] = ("", f"{said[at][1]}: {_one_line(content, 25)}")
        elif is_turn_start(m):
            said.append(("User", str(m.get("_display_content") or content)))

    def lines(cap: int, tools: bool = True) -> list[str]:
        return [
            f"- {label}: {_one_line(text, cap)}" if label else f"- {text}"
            for label, text in said
            if label or tools
        ]

    sizes = [text_tokens(text) for label, text in said if label]
    for tools in (True, False):
        # What the labels and the tool lines take is not there for the texts.
        rest = sum(4 if label else text_tokens(text) + 1 for label, text in said if label or tools)
        cap = _fair_share(sizes, tokens - rest)
        if cap >= min(30, max(sizes, default=0)):
            return "\n".join(lines(cap, tools))
    # Hundreds of messages. The first few say what the chat is about, the last few where it is.
    short = lines(30, tools=False)
    fits = max(6, tokens // 36)
    if len(short) > fits:
        first = fits // 3
        left_out = f"- … ({len(short) - fits} messages in between are not listed)"
        short = [*short[:first], left_out, *short[len(short) - (fits - first) :]]
    return "\n".join(short)


def _summary_tokens(room: int, older: int) -> int:
    """How long a summary of *older* tokens may be: a sixth of them or of the room, and never
    pages of it."""
    return min(max(120, min(room, older) // 6), 4000)


def _summary_message(
    older: list[dict],
    request: dict | None,
    room: int,
    summarize_with_model: Callable[[list[dict]], str | None] | None,
) -> dict:
    """The message that stands in for *older*. *request* is the person's message the model is
    still working on, when that is part of what is being summed up."""
    tokens = _summary_tokens(room, approx_tokens(older))
    text: str | None = None
    if summarize_with_model is not None:
        try:
            text = (summarize_with_model(older) or "").strip()
        except Exception:
            # Deliberate fallback to the plain list — but log it so a broken
            # summarizer model isn't silently masked.
            _log.warning("summarize_with_model failed; using the plain list", exc_info=True)
        if text:
            # A model asked for 200 words can still write 5,000.
            text = cut_middle(text, tokens, "the summary was too long")
    if not text:
        text = digest(older, tokens)
    if request is not None:
        asked = cut_middle(sent_text(request), max(200, room // 4), _TEXT_NOTE)
        text += f"\n\nThe request you are working on, in the user's words:\n{asked}"
    return {"role": "system", "content": f"{SUMMARY_MARKER}\n{text}", "_room": room}


# --------- making room ---------------------------------------------------


def forget_small_window(messages: list[dict], room: int) -> bool:
    """Undo shortening that was done for much less room than there is now.

    A chat taken from an 8k model to a 128k one (or whose context length was raised) should not
    stay cut to fit the 8k. Everything is still in the chat, so it is only a matter of dropping
    the stand-ins; `manage_context` makes new ones if it is still too long. Returns whether
    anything changed.
    """
    changed = False
    for m in messages:
        sent = m.get("_sent")
        if isinstance(sent, dict) and room > int(sent.get("room") or 0) * 3 // 2:
            del m["_sent"]
            changed = True
    first = 1 if _has_prompt(messages) else 0
    for i in range(len(messages) - 1, first, -1):
        # A summary that opens the chat has nothing above it to go back to: an older version
        # deleted what it stands for.
        if is_summary(messages[i]) and room > int(messages[i].get("_room") or 0) * 3 // 2:
            del messages[i]
            changed = True
    return changed


def chat_before(messages: list[dict], index: int) -> list[dict]:
    """The chat up to messages[index], for deleting that message and what follows.

    The summary that made room for the deleted part goes with it: what it stands for is still in
    the chat, and may well fit now. One that opens the chat has nothing above it, so it stays.
    """
    kept = messages[:index]
    first = 1 if _has_prompt(kept) else 0
    while len(kept) > first + 1 and (is_summary(kept[-1]) or _is_boundary(kept[-1])):
        kept.pop()
    return kept


def _shorten_read_results(messages: list[dict], start: int, goal: int, room: int) -> None:
    """Tool output and reasoning from before the model's last reply, oldest first, until *goal*
    is met."""
    read = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    request = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    used = approx_tokens(messages[start:])
    for i in range(start, read):
        m = messages[i]
        if used <= goal:
            return
        if i > request and sent_thinking(m):
            used -= text_tokens(sent_thinking(m))
            m["_sent"] = {**_sent(m), "thinking": False, "room": room}
        size = _message_tokens(m)
        if is_result(m) and size > _READ_RESULT_TOKENS * 2:
            _shorten(m, _READ_RESULT_TOKENS, _READ_NOTE, room)
            m["_sent"]["images"] = False
            used -= size - _message_tokens(m)


def _summarise_before(
    messages: list[dict],
    cut: int,
    room: int,
    summarize_with_model: Callable[[list[dict]], str | None] | None,
) -> None:
    """Put a summary in front of messages[cut], for everything above it."""
    first = 1 if _has_prompt(messages) else 0
    # From the messages themselves, not from the last summary of them: a summary of a summary
    # of a summary remembers nothing. One that opens the chat is all there is, so it stays.
    out = _declined(messages)
    older = [
        m
        for i, m in enumerate(messages[first:cut], first)
        if i not in out and not _is_boundary(m) and (i == first or not is_summary(m))
    ]
    request = None
    if cut >= len(messages) or not is_turn_start(messages[cut]):
        request = next((m for m in reversed(older) if is_turn_start(m)), None)
    summary = _summary_message(older, request, room, summarize_with_model)
    messages.insert(cut, summary)


def _condense_turns(
    messages: list[dict],
    start: int,
    *,
    goal: int,
    room: int,
    most: int,
    keep_recent: int,
    summarize_with_model: Callable[[list[dict]], str | None] | None,
) -> bool:
    """Sum up older turns so that the ones after them fit *goal*. Whole turns, never part of
    one: a tool call must not be separated from its result."""
    turns = [i for i in range(start, len(messages)) if is_turn_start(messages[i])]
    summary = _summary_tokens(room, approx_tokens(messages[start:]))
    cut: int | None = None
    for kept, i in enumerate(reversed(turns), 1):
        size = approx_tokens(messages[i:]) + summary
        if kept == 2 and size > most:
            # "Make that shorter" needs the last answer, or most of it: too long an answer has
            # its middle left out later on, so only the rest of that exchange has to fit.
            size -= _message_tokens(messages[turns[-1] - 1])
        if kept > keep_recent or not (size <= goal or kept == 1 or (kept == 2 and size <= most)):
            break
        cut = i
    if cut is None or cut <= start or all(is_summary(m) for m in messages[start:cut]):
        return False
    _summarise_before(messages, cut, room, summarize_with_model)
    return True


def _condense_steps(
    messages: list[dict],
    start: int,
    *,
    goal: int,
    room: int,
    most: int,
    summarize_with_model: Callable[[list[dict]], str | None] | None,
) -> bool:
    """Sum up the earlier steps of the request being worked on. A step is a reply of the model
    with the results of its tool calls, so a cut in front of a reply keeps every pair whole."""
    request = max((i for i, m in enumerate(messages) if is_turn_start(m)), default=start)
    first = max(request, start) + 1
    steps = [i for i in range(first, len(messages)) if messages[i].get("role") == "assistant"]
    if not steps:
        return False
    # The request is repeated in the summary, so the model still knows what it is doing.
    other = _summary_tokens(room, room) + min(text_tokens(sent_text(messages[request])), room // 4)
    sizes = {i: approx_tokens(messages[i:]) + other for i in steps[1:]}
    cut = next((i for i in sizes if sizes[i] <= goal), None)
    if cut is None:
        # The newest step, if it fits at all. Otherwise all of them are summed up: the model
        # wrote files too long to be sent back to it, and goes on from the list of them.
        cut = next((i for i in steps[-1:] if sizes.get(i, most) <= most * 3 // 4), len(messages))
    _summarise_before(messages, cut, room, summarize_with_model)
    return True


def _share_room(messages: list[dict], start: int, total: int, room: int) -> bool:
    """Cut the middle out of the longest texts until all of them fit *total*. Returns whether
    the person's own newest message was one of them."""
    texts = [m for m in messages[start:] if m.get("role") != "system"]
    sizes = [text_tokens(sent_text(m)) for m in texts]
    # Tool calls and images can't be cut, so the texts share what those leave. The notes that
    # say what was left out take some room too.
    other = approx_tokens(messages[start:]) - sum(sizes)
    long = sum(1 for size in sizes if size > _MIN_TEXT_TOKENS)
    left = total - other - 40 * long
    newest = next((m for m in reversed(texts) if is_turn_start(m)), None)
    # What was just asked stays whole if cutting the rest is enough.
    rest = [size for m, size in zip(texts, sizes) if m is not newest]
    cap = _fair_share(rest, left - (sum(sizes) - sum(rest)))
    all_of_them = cap < min(_MIN_TEXT_TOKENS, max(rest, default=_MIN_TEXT_TOKENS))
    if all_of_them:
        cap = _fair_share(sizes, left)
    cap = max(_MIN_TEXT_TOKENS // 2, cap)
    request_cut = False
    for m, size in zip(texts, sizes):
        if size > max(cap, _MIN_TEXT_TOKENS) and (all_of_them or m is not newest):
            _shorten(m, cap, _RESULT_NOTE if is_result(m) else _TEXT_NOTE, room)
            request_cut = request_cut or m is newest
    return request_cut


def manage_context(
    messages: list[dict],
    *,
    max_tokens: int = 12000,
    limit: int = 0,
    keep_recent: int = 12,
    summarize_with_model: Callable[[list[dict]], str | None] | None = None,
    force: bool = False,
) -> CompactReport:
    """Make the model's view of *messages* fit *max_tokens*, system prompt included.

    `limit` is the most a request may take, for what was not read yet and the last answer.
    `force` condenses older turns although they fit: the person asked for it (/compact).
    `summarize_with_model` writes the summary; without it, or when it fails, the older
    messages become a plain list (`digest`).
    """
    before = approx_tokens(view(messages))
    if before <= max_tokens and not force:
        return CompactReport(False, before, before, "noop")
    prompt = approx_tokens(messages[:1]) if _has_prompt(messages) else 0
    # Never nothing: with a system prompt larger than the budget there is no answer that fits,
    # but a cut to zero would take the person's message with it.
    room = max(2 * _MIN_TEXT_TOKENS, max_tokens - prompt)
    most = max(room, limit - prompt)
    goal = room // 2
    how: dict[str, Any] = {
        "goal": goal,
        "room": room,
        "most": most,
        "summarize_with_model": summarize_with_model,
    }

    def used() -> int:
        return approx_tokens(messages[_view_start(messages) :])

    if used() > room:
        _shorten_read_results(messages, _view_start(messages), goal, room)
    summarised = False
    # With the tool output gone, a chat that is still three quarters full is full of talk.
    if force or used() > room * 3 // 4:
        summarised = _condense_turns(
            messages, _view_start(messages), keep_recent=keep_recent, **how
        )
    steps = 0
    if used() > room * 3 // 4:
        # Nothing older is left to sum up, but a long job may have dozens of steps behind it.
        steps = sum(1 for m in messages[_view_start(messages) :] if m.get("role") == "assistant")
    if steps > _MANY_STEPS:
        summarised = _condense_steps(messages, _view_start(messages), **how) or summarised
    request_cut = False
    if used() > most:
        # Not all of it: the next message has to fit as well.
        request_cut = _share_room(messages, _view_start(messages), most * 4 // 5, room)
    if used() > most:
        summarised = _condense_steps(messages, _view_start(messages), **how) or summarised
    if summarised:
        _drop_old_summaries(messages)
    after = approx_tokens(view(messages))
    return CompactReport(
        triggered=summarised or after < before,
        before=before,
        after=after,
        strategy="autoCompact" if summarised else "shortened",
        summary_added=summarised,
        request_cut=request_cut,
    )


def _drop_old_summaries(messages: list[dict]) -> None:
    """Keep the newest summary only. The one before it stood for messages that are still in the
    chat and that the newest one covers as well."""
    first = 1 if _has_prompt(messages) else 0
    newest = _view_start(messages)
    for i in range(newest - 1, first, -1):
        if is_summary(messages[i]) or _is_boundary(messages[i]):
            del messages[i]
