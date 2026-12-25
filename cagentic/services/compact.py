"""Context management.

Layout of the conversation buffer:

    [system prompt]
    [compacted summary of older messages]   ← optional
    [<<COMPACT_BOUNDARY>>] (system marker)  ← inserted by auto_compact
    [recent messages — full fidelity]
    [current turn]

Three compression strategies:
    autoCompact      — LLM-summarize messages before the boundary
    snipCompact      — remove zombie messages (empty / duplicate)
    contextCollapse  — merge consecutive same-role messages

Helpers:
    find_compact_boundary(messages)   index of last boundary or -1
    messages_after_boundary(messages) slice after the boundary
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Callable

BOUNDARY_MARKER = "<<COMPACT_BOUNDARY>>"
SUMMARY_MARKER = "<<COMPACT_SUMMARY>>"

_log = logging.getLogger(__name__)

# A single inlined base64 image (e.g. a browser screenshot) costs the model a
# fixed-ish chunk of context regardless of the raw byte length, which itself
# is enormous and would otherwise dominate a char/4 estimate. Charge a flat
# per-image cost so the estimator reflects real context pressure without
# being dominated by base64 noise.
_IMAGE_TOKEN_COST = 1000


@dataclass
class CompactReport:
    triggered: bool
    before: int
    after: int
    strategy: str
    summary_added: bool = False


def _approx_message_tokens(m: dict) -> int:
    """Estimate the token cost of a single message, counting not just the
    text content but also any assistant ``tool_calls`` payload (serialized)
    and a fixed cost per inlined base64 image. The naive char/4-of-content
    estimate ignored both, undercounting context so compaction under-fired."""
    total = len(str(m.get("content") or "")) // 4
    tcs = m.get("tool_calls")
    if tcs:
        try:
            total += len(json.dumps(tcs, default=str)) // 4
        except (TypeError, ValueError):
            total += len(str(tcs)) // 4
    images = m.get("images")
    if images:
        try:
            total += _IMAGE_TOKEN_COST * len(images)
        except TypeError:
            total += _IMAGE_TOKEN_COST
    return total


def _approx_tokens(messages: list[dict]) -> int:
    total = sum(_approx_message_tokens(m) for m in messages)
    # Reasoning goes back to the model only while it works on the same request
    # (engine.normalize_messages_for_api), so older reasoning costs nothing.
    for m in reversed(messages):
        if m.get("role") == "user":
            break
        total += len(str(m.get("thinking") or "")) // 4
    return total


# Public alias — the engine and agent shim import this so the token estimate
# (which counts tool_calls payloads and inlined images, not just content) lives
# in exactly one place instead of being re-implemented as a naive char/4 inline.
def approx_tokens(messages: list[dict]) -> int:
    """Estimate the token cost of a message list (centralized estimator)."""
    return _approx_tokens(messages)


def approx_schema_tokens(schemas: object) -> int:
    """Estimate what the tool definitions cost on the wire.

    They ride along with every single request, so leaving them out of the budget
    undercounts it by however many tools are enabled. With a couple of dozen
    tools that is thousands of tokens — enough that compaction never fires and
    the model rejects the request outright, which reads to the user as a
    connection failure rather than a full context.
    """
    if not schemas:
        return 0
    try:
        return len(json.dumps(schemas, default=str)) // 4
    except (TypeError, ValueError):
        return len(str(schemas)) // 4


def find_compact_boundary(messages: list[dict]) -> int:
    """Index of the last boundary marker, or -1 if absent."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "system" and BOUNDARY_MARKER in (m.get("content") or ""):
            return i
    return -1


def messages_after_boundary(messages: list[dict]) -> list[dict]:
    idx = find_compact_boundary(messages)
    return messages[idx + 1 :] if idx >= 0 else list(messages)


# --------- snipCompact ---------------------------------------------------


def snip_compact(messages: list[dict]) -> int:
    """Drop empty / duplicate-consecutive messages. Returns the number dropped.

    It used to strip old reasoning too. That is not what the model is sent any more, and doing it
    here emptied the "Thought" blocks of a saved chat two replies back and announced the few
    hundred characters as "Older messages condensed" (Mete's screenshot, Dec 25 2026).
    """
    kept: list[dict] = []
    removed = 0
    for m in messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        tool_calls = m.get("tool_calls") or []
        # Empty assistant messages with no tool_calls are zombies. One with reasoning is a reply
        # the user stopped, or a model that thought and then said nothing.
        if role == "assistant" and not content and not tool_calls and not m.get("thinking"):
            removed += 1
            continue
        # Drop exact-duplicate consecutive user/system frames.
        #
        # Only those two roles: this used to apply to EVERY role, which silently
        # deleted the second of two identical consecutive `tool` results. The
        # engine deliberately allows a same-turn fan-out of identical calls, so
        # that pattern is normal — and dropping one result left its tool_call
        # unanswered, which OpenAI and Anthropic both reject with a 400 on the
        # next request. Assistant frames are excluded for the mirror-image
        # reason: two may share content ("") but carry different tool_calls.
        if (
            role in ("user", "system")
            and kept
            and kept[-1].get("role") == role
            and not kept[-1].get("tool_calls")
            and not tool_calls
            and not m.get("_id")
            and (kept[-1].get("content") or "") == (m.get("content") or "")
        ):
            removed += 1
            continue
        kept.append(m)
    if removed:
        messages.clear()
        messages.extend(kept)
    return removed


# --------- contextCollapse -----------------------------------------------


def context_collapse(messages: list[dict]) -> int:
    """Merge consecutive same-role plain-text messages. Returns count merged.

    A message with an ``_id`` is one the user sent, so the saved chat keeps it as it is: two in a
    row (the first got no reply) used to become one bubble, and from then on Edit and Regenerate
    replaced a later message than the one picked. The request to the model has no ids, and there
    they are merged (engine._request_messages).
    """
    if len(messages) < 2:
        return 0
    out: list[dict] = []
    merged = 0
    for m in messages:
        role = m.get("role")
        # Don't collapse messages that carry tool_calls or names — they have structure.
        plain = role in ("user", "assistant") and not m.get("tool_calls") and not m.get("name")
        if (
            plain
            and out
            and out[-1].get("role") == role
            and not out[-1].get("tool_calls")
            and not out[-1].get("name")
            and not (m.get("_id") or out[-1].get("_id"))
        ):
            prev = out[-1]
            prev["content"] = (
                (prev.get("content") or "") + "\n\n" + (m.get("content") or "")
            ).strip()
            if m.get("images"):
                prev["images"] = [*(prev.get("images") or []), *m["images"]]
            merged += 1
            continue
        out.append(m)
    if merged:
        messages.clear()
        messages.extend(out)
    return merged


# --------- autoCompact ---------------------------------------------------

_FALLBACK_BULLETS_LIMIT = 80
# Earlier this kept only the LAST line (160 chars) of each assistant
# message, which threw away the substantive answer to whatever the user
# had asked. The summary became "user asked X · assistant wrote a closing
# sentence" with the actual content gone, so a follow-up turn ("compare
# to the X we just talked about") had nothing to ground itself in. Keep
# meaningfully more — the head of the message, where the answer is.
_USER_BUDGET = 400
_ASSISTANT_BUDGET = 700
_TOOL_BUDGET = 320


def _flatten(text: str, limit: int) -> str:
    """Collapse whitespace and cap to `limit` chars, with an ellipsis if cut."""
    if not text:
        return ""
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= limit:
        return flat
    return flat[: max(1, limit - 1)] + "…"


def _bulletize(messages: list[dict]) -> str:
    bullets: list[str] = []
    for m in messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role == "assistant":
            if content:
                # Was last-line-only — that erased every long answer. Keep
                # the gist (head of the message) so the next turn can
                # actually reason about what was discussed.
                bullets.append(f"- assistant: {_flatten(content, _ASSISTANT_BUDGET)}")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {}) or {}
                bullets.append(f"  - called {fn.get('name', '?')}")
        elif role == "tool":
            head = _flatten(content, _TOOL_BUDGET)
            bullets.append(f"- tool {m.get('name', '?')}: {head}")
        elif role == "user":
            head = _flatten(content, _USER_BUDGET)
            if head:
                bullets.append(f"- user: {head}")
        elif role == "system" and SUMMARY_MARKER in content:
            bullets.append(f"- prior compacted context: {_flatten(content, _ASSISTANT_BUDGET)}")
    return "\n".join(bullets[-_FALLBACK_BULLETS_LIMIT:])


def auto_compact(
    messages: list[dict],
    *,
    max_tokens: int = 12000,
    keep_recent: int = 12,
    summarize_with_model: Callable[[list[dict]], str | None] | None = None,
) -> CompactReport:
    """Compact `messages` in place if it crosses `max_tokens`.

    If `summarize_with_model` is provided, calls it with the older slice and
    expects a string summary back (e.g. an Ollama chat call); otherwise falls
    back to a deterministic bulleted summary.
    """
    before = _approx_tokens(messages)
    if before <= max_tokens:
        return CompactReport(False, before, before, "noop")

    head: list[dict] = []
    if (
        messages
        and messages[0].get("role") == "system"
        and SUMMARY_MARKER not in str(messages[0].get("content") or "")
    ):
        head.append(messages[0])

    # Start the middle slice right after the head (the system prompt). The
    # previous compaction's "[older context, compacted]" summary lives before
    # the boundary marker, so the old `boundary_idx + 1` start EXCLUDED it from
    # both head and middle — dropping it outright on every re-compaction and
    # cumulatively losing all older context. Folding the existing summary into
    # the new middle (re-summarizing it) preserves it as a roll-up instead.
    middle_start = len(head)

    # Keep complete recent user turns rather than an arbitrary message count,
    # which could split an assistant tool call from its result.
    user_turns = [
        i
        for i, message in enumerate(messages)
        if message.get("role") == "user"
        and not str(message.get("content") or "").startswith(("Tool result for ", "[background] "))
    ]
    if len(user_turns) > keep_recent:
        tail_start = user_turns[-keep_recent]
    else:
        # Every real user turn is recent, so there is nothing safe to remove.
        # This also makes repeated compaction requests idempotent when the
        # retained tail alone remains above the requested threshold.
        tail_start = middle_start
    tail = messages[tail_start:]
    middle = messages[middle_start:tail_start]

    if not middle:
        return CompactReport(False, before, before, "noop")

    summary_text: str | None = None
    if summarize_with_model is not None:
        try:
            summary_text = summarize_with_model(middle)
        except Exception:
            # Deliberate fallback to the deterministic bulletizer — but log it
            # so a broken summarizer model isn't silently masked.
            _log.warning("summarize_with_model failed; using bulletized fallback", exc_info=True)
            summary_text = None
    if not summary_text:
        summary_text = _bulletize(middle)

    summary_msg = {
        "role": "system",
        "content": SUMMARY_MARKER + "\n" + summary_text,
    }
    boundary_msg = {"role": "system", "content": BOUNDARY_MARKER}

    new_messages = head + [summary_msg, boundary_msg] + tail
    messages.clear()
    messages.extend(new_messages)
    after = _approx_tokens(messages)
    return CompactReport(
        triggered=True,
        before=before,
        after=after,
        strategy="autoCompact",
        summary_added=True,
    )


# --------- one-stop ------------------------------------------------------


def manage_context(
    messages: list[dict],
    *,
    max_tokens: int = 12000,
    keep_recent: int = 12,
    summarize_with_model: Callable[[list[dict]], str | None] | None = None,
) -> list[CompactReport]:
    """Run the three strategies in order: snip → collapse → auto."""
    reports: list[CompactReport] = []
    # Capture the REAL token count before each mutation rather than back-
    # computing a fabricated `before` from a fixed per-change fudge factor.
    before = _approx_tokens(messages)
    snipped = snip_compact(messages)
    if snipped:
        after = _approx_tokens(messages)
        reports.append(CompactReport(True, before, after, "snipCompact"))
        before = after
    merged = context_collapse(messages)
    if merged:
        after = _approx_tokens(messages)
        reports.append(CompactReport(True, before, after, "contextCollapse"))
        before = after
    r = auto_compact(
        messages,
        max_tokens=max_tokens,
        keep_recent=keep_recent,
        summarize_with_model=summarize_with_model,
    )
    if r.triggered:
        reports.append(r)
    return reports
