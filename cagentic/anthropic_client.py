"""Anthropic Claude API client.

Exposes the same interface as OllamaClient so the engine can drive any
Claude model without modification.

Message-format translation (Ollama ↔ Anthropic):
- system   : top-level ``system`` field, not inside the message list
- tool call: assistant content block  {"type":"tool_use","id":…,"name":…,"input":{…}}
- tool result: user content block     {"type":"tool_result","tool_use_id":…,"content":…}
- reasoning: content blocks that only the service can read, and that have to come back
             exactly as they were. The chat has no place for those, so the client
             remembers the replies it got: see ``_settle_thoughts``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from typing import Any, Generator, Iterator, NamedTuple

import requests

from .openai_client import (
    CloudError,
    explain_no_answer,
    name_of,
    read_error,
    read_events,
    refusal,
    refused_midway,
)

_log = logging.getLogger(__name__)

# Anthropic requires an explicit max_tokens. 8192 was hard-coded and far below
# what current Claude models can emit, silently truncating long answers. This is the
# most that every one of them takes, and what they think counts towards it.
_DEFAULT_MAX_TOKENS = 64000


class AnthropicError(CloudError):
    """Raised on Anthropic API errors."""


_BUILTIN_MODELS = [
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
]

_API_URL = "https://api.anthropic.com/v1/messages"
_API_VERSION = "2023-06-01"
_NOT_ANTHROPIC = (
    "Something else answered instead of Anthropic, most likely a sign-in page of your network or a "
    "filter. Open a website in your browser to check, then try again."
)

# The ways a reply ends that is all there. Only such a one goes back word for word.
_WHOLE = ("end_turn", "tool_use", "stop_sequence")

# Anthropic allows at most 4 cache breakpoints per request. We spend them on
# the two stable prefixes (tools, system) and a rolling pair at the tail of the
# conversation — see _apply_cache_control for why the tail gets two.
_MAX_CACHE_BREAKPOINTS = 4
_CACHE_CONTROL = {"type": "ephemeral"}

# Block types Anthropic accepts a cache_control marker on. Marking anything
# else is a 400, so a message whose tail block isn't one of these is skipped
# rather than marked.
_CACHEABLE_BLOCKS = {"text", "tool_use", "tool_result", "image", "document"}


# Model families that still accept `temperature` / `top_p` / `top_k`.
#
# Anthropic REMOVED the sampling parameters on the newer families: sending
# `temperature` to Opus 4.7/4.8/5, Sonnet 5, Fable 5 or Mythos 5 returns a 400.
# Cagentic sets temperature on every request (QueryEngine defaults it to 0.4),
# so without this filter those models cannot be used at all — every turn fails
# before it starts.
#
# This is an ALLOW-list rather than a deny-list on purpose. The two mistakes are
# not symmetric: omitting the parameter for a model that would have accepted it
# just means the model uses its own default sampling, while sending it to one
# that rejects it costs the entire request. An unrecognised (likely newer) model
# therefore gets no sampling parameters.
_SAMPLING_OK_PREFIXES = (
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-5",
    "claude-opus-4-6",
    "claude-sonnet-4-0",
    "claude-sonnet-4-5",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
)


def _accepts_sampling_params(model: str) -> bool:
    """True when this model still honours `temperature` and friends."""
    name = (model or "").split(":", 1)[-1].strip().lower()
    return name.startswith(_SAMPLING_OK_PREFIXES)


class _Thinks(NamedTuple):
    """How a model is made to think, and how it is kept from it."""

    on: str = "adaptive"  # or "enabled", which wants to know how much
    off: str | None = None  # what turns it off; "" leaves the field out, None is a model that
    # always thinks
    effort: bool = True


# As documented in December 2026. What isn't here can't be kept from thinking (Fable, Mythos, Opus
# 5.5 and the 5.6 models), and a model that comes after them is taken to be like them.
_THINKS = {
    "claude-haiku-4-5": _Thinks("enabled", "", effort=False),
    "claude-opus-4-5": _Thinks("enabled", ""),
    "claude-opus-4-6": _Thinks(off=""),
    "claude-sonnet-4-6": _Thinks(off=""),
    "claude-opus-4-7": _Thinks(off=""),
    "claude-opus-4-8": _Thinks(off=""),
    "claude-opus-5": _Thinks(off="disabled"),
    "claude-sonnet-5": _Thinks(off="disabled"),
    "claude-haiku-5-5": _Thinks(off="disabled"),
    "claude-sonnet-5-5": _Thinks(off="between_tools"),
}
# For the ones that want to know how much.
_THOUGHTS = {"low": 2048, "medium": 8192, "high": 24576}
_THOUGHT_BLOCKS = ("thinking", "redacted_thinking")
_REPLIES_KEPT = 300


def _thinks(model: str) -> _Thinks:
    name = model.split(":", 1)[-1].strip().lower()
    return _THINKS.get(re.sub(r"-\d{8}$", "", name), _Thinks())


def _after(before: str, what: Any) -> str:
    """A fingerprint of a request up to and including *what*."""
    text = before + json.dumps(what, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class _Thought(NamedTuple):
    """Where a block of reasoning belongs. The service refuses the whole request when what comes
    before one isn't what it was, or when one in between is missing."""

    before: str  # everything in front of it, as `_after` has it
    previous: str  # the reasoning before it, by its signature


class _Asked(NamedTuple):
    """A request that was answered."""

    response: requests.Response
    name: str  # of the chat so far, see `name_of`
    place: _Thought  # of the reply that is coming


def _make_tool_id() -> str:
    return f"toolu_{uuid.uuid4().hex[:12]}"


def _as_blocks(content: Any) -> list[dict]:
    """Normalise a message's content to a list of Anthropic content blocks."""
    if isinstance(content, list):
        return content
    text = str(content or "")
    return [{"type": "text", "text": text}] if text else []


def _mark_last_block(blocks: list[dict]) -> bool:
    """Attach cache_control to the final block. True if a marker was placed."""
    if not blocks:
        return False
    last = blocks[-1]
    if not isinstance(last, dict) or last.get("type") not in _CACHEABLE_BLOCKS:
        return False
    last["cache_control"] = dict(_CACHE_CONTROL)
    return True


def _merge_consecutive(messages: list[dict]) -> list[dict]:
    """Merge back-to-back messages of the same role.

    Anthropic rejects requests where two ``user`` messages appear in a row
    (or two ``assistant`` messages).  We collapse consecutive same-role
    messages by concatenating their content blocks.
    """
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        if out and out[-1]["role"] == role:
            prev = out[-1]["content"]
            # Normalise both sides to lists of blocks
            if isinstance(prev, str):
                prev = [{"type": "text", "text": prev}] if prev else []
            if isinstance(content, str):
                content = [{"type": "text", "text": content}] if content else []
            out[-1]["content"] = prev + content
        else:
            out.append({"role": role, "content": content})
    return out


class AnthropicClient:
    """HTTP wrapper around the Anthropic Messages API."""

    takes_effort = True  # "effort" and "think" among the options of a request

    def __init__(self, api_key: str, timeout: float = 600.0, prompt_cache: bool = True) -> None:
        self.api_key = api_key
        self.timeout = timeout
        # Prompt caching is on by default: an agent loop re-sends the system
        # prompt, ~120 tool schemas and the whole transcript on every single
        # step, and without breakpoints all of it is re-billed at full price.
        self.prompt_cache = prompt_cache
        # What a model turned out not to take, once it said so.
        self._refused: dict[str, set[str]] = {}
        self._longest: dict[str, int] = {}
        # Replies word for word, by the name of the chat they end, and where their thoughts belong.
        self._replies: dict[str, list[dict]] = {}
        self._thoughts: dict[str, _Thought] = {}
        self._keeping = threading.Lock()
        self._session = requests.Session()
        self._session.headers.update(
            {
                "x-api-key": api_key,
                "anthropic-version": _API_VERSION,
                "Content-Type": "application/json",
            }
        )

    # ------------------------------------------------------------------
    # Model listing
    # ------------------------------------------------------------------

    def list_models(self) -> list[str]:
        return [f"anthropic:{m}" for m in _BUILTIN_MODELS]

    # ------------------------------------------------------------------
    # Message / tool format conversion
    # ------------------------------------------------------------------

    def _convert_messages(self, messages: list[dict]) -> tuple[str, list[dict]]:
        """Convert Cagentic's OpenAI-style messages to Anthropic format.

        Returns (system_text, anthropic_messages).
        """
        system, norm, _name = self._convert(messages)
        return system, norm

    def _convert(self, messages: list[dict]) -> tuple[str, list[dict], str]:
        """The same, and the name of the chat that this request holds."""
        system = name = ""
        # pending_ids maps tool name → [call_id, ...] FIFO so we can match
        # tool-result messages back to the corresponding tool_use id.
        pending: dict[str, list[str]] = {}
        raw: list[dict] = []

        for m in messages:
            role = m.get("role", "")
            content = m.get("content") or ""
            name = name_of(name, m)

            if role == "system":
                # Concatenate rather than overwrite — the engine may emit a
                # base prompt plus a per-session addendum, and dropping the
                # earlier one would silently lose context.
                system = (system + "\n" + content) if system else content
                continue

            if role == "assistant":
                tcs = m.get("tool_calls") or []
                if reply := self._replies.get(name):
                    # Copies, because a cache mark goes on the last one.
                    raw.append({"role": "assistant", "content": [dict(b) for b in reply]})
                    for tc in tcs:
                        called = (tc.get("function") or {}).get("name", "")
                        pending.setdefault(called, []).append(tc["id"])
                elif tcs:
                    blocks: list[dict] = []
                    if content:
                        blocks.append({"type": "text", "text": content})
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        cid = tc.get("id") or _make_tool_id()
                        called = fn.get("name", "")
                        args = fn.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": cid,
                                "name": called,
                                "input": args,
                            }
                        )
                        pending.setdefault(called, []).append(cid)
                    raw.append({"role": "assistant", "content": blocks})
                elif content.strip():
                    # A message with only reasoning in it has nothing to send, and
                    # Anthropic refuses an empty one.
                    raw.append({"role": "assistant", "content": content})
                continue

            if role == "tool":
                called = m.get("name", "")
                queue = pending.get(called, [])
                if not queue:
                    # Orphan tool result — its originating tool_use was dropped
                    # during compaction. Fabricating an id here references a
                    # tool_use that doesn't exist, which Anthropic rejects with
                    # a 400. Skip the orphan instead.
                    _log.warning(
                        "dropping orphan tool result for %r with no matching tool_use", called
                    )
                    continue
                cid = queue.pop(0)
                raw.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": cid,
                                "content": str(content),
                            }
                        ],
                    }
                )
                continue

            # user / other
            raw.append({"role": "user", "content": content})

        return system, _merge_consecutive(raw), name

    @staticmethod
    def _convert_tools(tools: list[dict]) -> list[dict]:
        """Convert OpenAI tool schemas to Anthropic tool schemas."""
        result = []
        for t in tools:
            fn = t.get("function") or {}
            params = fn.get("parameters") or {"type": "object", "properties": {}}
            result.append(
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "input_schema": params,
                }
            )
        return result

    @staticmethod
    def _parse_response(data: dict) -> dict:
        """Build an Ollama-compatible message dict from an Anthropic response."""
        blocks = [b for b in data.get("content") or [] if isinstance(b, dict)]
        thoughts = [b.get("thinking") or "" for b in blocks if b.get("type") == "thinking"]
        text, after = "", ""
        for block in blocks:
            kind = block.get("type") or ""
            if kind == "text":
                text += "\n\n" if text and after != "text" else ""
                text += block.get("text") or ""
            after = kind
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": text,
            "tool_calls": [
                {
                    "id": block.get("id"),
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": block.get("input", {}),
                    },
                }
                for block in blocks
                if block.get("type") == "tool_use"
            ],
        }
        if thinking := "\n\n".join(t for t in thoughts if t.strip()):
            msg["thinking"] = thinking
        usage = data.get("usage") or {}
        if usage:
            # Surfaced so the caller can report what prompt caching actually
            # saved — a breakpoint that silently stops matching is otherwise
            # invisible.
            msg["usage"] = {
                "input": usage.get("input_tokens", 0),
                "output": usage.get("output_tokens", 0),
                "cache_read": usage.get("cache_read_input_tokens", 0),
                "cache_write": usage.get("cache_creation_input_tokens", 0),
            }
        if data.get("stop_reason") == "max_tokens":
            # Response hit the output cap — surface so the engine warns and the
            # user knows the answer is cut short.
            msg["truncated"] = True
            msg["stop_reason"] = "max_tokens"
        return msg

    @staticmethod
    def _resolve_max_tokens(options: dict | None) -> int:
        if options:
            for key in ("max_tokens", "max_completion_tokens", "num_predict"):
                val = options.get(key)
                if isinstance(val, int) and val > 0:
                    return val
        return _DEFAULT_MAX_TOKENS

    @staticmethod
    def _apply_cache_control(body: dict) -> None:
        """Place cache breakpoints on the request's stable prefix and its tail.

        Budget is 4 markers, spent as:

          1. last tool schema  — covers every tool definition (the largest
             fixed cost: ~120 schemas re-sent on every step of every turn)
          2. system prompt     — stable for the life of the session
          3/4. the last two messages — a *rolling* pair. Each request writes a
             cache entry ending at its own tail; the next request in the same
             agent loop (one more tool result appended) matches that entry as a
             prefix and reads it back at ~10% of the input price. Two markers
             rather than one so a re-tried or edited final message still leaves
             an intact breakpoint behind it to read from.

        Markers are placed innermost-last so a message that can't carry one
        (empty content, or a block type Anthropic won't accept) simply yields
        its slot to an earlier message instead of wasting it.
        """
        used = 0

        tools = body.get("tools")
        if tools:
            tools[-1]["cache_control"] = dict(_CACHE_CONTROL)
            used += 1

        system = body.get("system")
        if system:
            # A str system prompt has to become a block list to carry a marker.
            if isinstance(system, str):
                system = [{"type": "text", "text": system}]
                body["system"] = system
            if _mark_last_block(system):
                used += 1

        messages = body.get("messages") or []
        # Normalise EVERY message to block form, not just the ones that end up
        # marked. A cache read only happens on a byte-identical prefix, and if
        # marking is what promotes a message from "text" to [{"type":"text"}],
        # then a message drifting out of the rolling window silently changes
        # the prefix representation and voids the cache for everything after
        # it. Uniform shape makes request N's prefix identical to N+1's.
        for m in messages:
            m["content"] = _as_blocks(m.get("content"))

        remaining = _MAX_CACHE_BREAKPOINTS - used
        for m in reversed(messages):
            if remaining <= 0:
                break
            if _mark_last_block(m["content"]):
                remaining -= 1

    def _build_body(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        options: dict | None,
        stream: bool,
    ) -> dict:
        return self._compose(model, messages, tools, options, stream)[0]

    def _compose(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        options: dict | None,
        stream: bool,
        thoughts: bool = True,
    ) -> tuple[dict, str, _Thought]:
        """The request, the name of the chat in it, and the place of the reply to it. Without the
        reasoning of earlier replies when *thoughts* is off."""
        options = options or {}
        system, norm, name = self._convert(messages)
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": min(
                self._resolve_max_tokens(options), self._longest.get(model, 1_000_000)
            ),
            "messages": norm,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = self._convert_tools(tools)
        place = self._settle_thoughts(body, thoughts)
        body.update(self._thinking(model, options, body["max_tokens"]))
        thinks = body.get("thinking", {}).get("type") in ("adaptive", "enabled")
        # A model that thinks takes no other temperature than its own.
        if (
            options.get("temperature") is not None
            and _accepts_sampling_params(model)
            and not thinks
        ):
            body["temperature"] = min(1.0, options["temperature"])
        for field in self._refused.get(model, ()):
            body.pop(field, None)
        if stream:
            body["stream"] = True
        if self.prompt_cache:
            self._apply_cache_control(body)
        return body, name, place

    @staticmethod
    def _thinking(model: str, options: dict, longest: int) -> dict[str, Any]:
        """The fields for "Think before answering" and the effort dial. None for a caller that says
        neither: the model then does as it always does."""
        kind, effort, off = _thinks(model), options.get("effort"), options.get("think") is False
        thinking: dict[str, Any] = {}
        if off and kind.off is not None:
            thinking = {"type": kind.off} if kind.off else {}
        elif "think" in options:
            # Without `display` most models think in silence, and the pause looks like a fault.
            thinking = {"type": kind.on, "display": "summarized"}
            if off and effort != "high":
                effort = "low"  # it can't be kept from thinking, only made to be short about it
            if kind.on == "enabled":
                most = min(_THOUGHTS.get(str(effort), 8192), longest - 1024)
                thinking = {**thinking, "budget_tokens": most} if most >= 1024 else {}
        return {
            **({"thinking": thinking} if thinking else {}),
            **({"output_config": {"effort": effort}} if effort and kind.effort else {}),
        }

    def _settle_thoughts(self, body: dict, keep: bool) -> _Thought:
        """Take out the reasoning that can't go with this request, and return the place of the
        reply that is coming.

        A model picks up its thoughts where it left off when they come back with the next step. But
        a block of them is good only behind exactly what it was written behind, and only together
        with the one before it. When instructions, tools or an earlier message changed since (a
        shortened chat, another folder), the service refuses the request, so those stay out.
        """
        here = _after("", [body.get("system"), body.get("tools")])
        found: list[tuple[dict, str, bool, str]] = []
        for m in body["messages"]:
            here = _after(here, m["role"])
            m["content"] = _as_blocks(m["content"])
            for block in m["content"]:
                if block.get("type") not in _THOUGHT_BLOCKS:
                    here = _after(here, block)
                    continue
                sign = block.get("signature") or block.get("data") or ""
                place = self._thoughts.get(sign)
                fits = keep and place is not None and place.before == here
                found.append((block, sign, fits, place.previous if place else ""))
        going: dict[int, str] = {}
        wanted = ""
        for block, sign, fits, previous in reversed(found):
            if going and (not fits or sign != wanted):
                break
            if fits:
                going[id(block)], wanted = sign, previous
        for m in body["messages"]:
            m["content"] = [
                b for b in m["content"] if b.get("type") not in _THOUGHT_BLOCKS or id(b) in going
            ]
        return _Thought(_after(here, "assistant"), next(iter(going.values()), ""))

    def _keep(self, asked: _Asked, message: dict, blocks: list[dict]) -> None:
        """Remember a reply as it came, for the request that will follow it."""
        here, previous = asked.place
        thoughts: dict[str, _Thought] = {}
        for block in blocks:
            if block.get("type") not in _THOUGHT_BLOCKS:
                here = _after(here, block)
                continue
            sign = block.get("signature") or block.get("data")
            if not sign:
                return
            thoughts[sign] = _Thought(here, previous)
            previous = sign
        if not thoughts or len(thoughts) == len(blocks):
            return  # nothing in it that the chat doesn't have, or nothing but thoughts
        with self._keeping:
            self._thoughts.update(thoughts)
            self._replies[name_of(asked.name, message)] = blocks
            while len(self._replies) > _REPLIES_KEPT:
                del self._replies[next(iter(self._replies))]
            while len(self._thoughts) > 4 * _REPLIES_KEPT:
                del self._thoughts[next(iter(self._thoughts))]

    def _ask(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        options: dict | None,
        *,
        stream: bool,
    ) -> _Asked:
        """Send a request; the response is a good one, or an AnthropicError says why not. A field
        that a model turns out not to take is left out from then on."""
        thoughts = True
        while True:
            body, name, place = self._compose(model, messages, tools, options, stream, thoughts)
            try:
                r = self._session.post(_API_URL, json=body, stream=stream, timeout=self.timeout)
                if r.ok:
                    return _Asked(r, name, place)
                with r:
                    status, text, headers = r.status_code, r.text[:20_000], r.headers
            except requests.RequestException as e:
                words, retry = explain_no_answer("Anthropic", e)
                raise AnthropicError(words, retry=retry) from e
            if status == 400:
                said = read_error(text).text
                if said.startswith("messages.") and thoughts and "`thinking`" in said:
                    thoughts = False
                    continue
                if self._learn(model, body, said):
                    continue
            raise refusal(AnthropicError, "Anthropic", status, text, model, headers)

    def _learn(self, model: str, body: dict, said: str) -> bool:
        """Whether a refusal is about something the request can do without."""
        if limit := re.match(r"max_tokens: \d+ > (\d+)", said):
            self._longest[model] = int(limit[1])
            return int(limit[1]) < body["max_tokens"]
        if said.startswith("messages."):
            return False
        for field, words in (
            ("temperature", r"temperature"),
            ("thinking", r"[\"`]?thinking\.|adaptive thinking|support(s|ed)? thinking"),
            ("output_config", r"effort"),
        ):
            if field in body and re.search(words, said):
                self._refused.setdefault(model, set()).add(field)
                return True
        return False

    # ------------------------------------------------------------------
    # Non-streaming chat
    # ------------------------------------------------------------------

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
    ) -> dict:
        asked = self._ask(model, messages, tools, options, stream=False)
        try:
            data = asked.response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise AnthropicError(_NOT_ANTHROPIC, retry=False)
        message = self._parse_response(data)
        if data.get("stop_reason") in _WHOLE:
            self._keep(asked, message, data.get("content") or [])
        return message

    def short_answer(self, model: str, prompt: str, limit: int = 32) -> str:
        """A few words for the app itself, such as a chat's name, without paying for thoughts about
        it. *limit* is for local models: here what little it does think would count towards it."""
        ask = [{"role": "user", "content": prompt}]
        options = {"temperature": 0.2, "effort": "low", "think": False}
        return self.chat(model, ask, None, options).get("content") or ""

    # ------------------------------------------------------------------
    # Streaming chat
    # ------------------------------------------------------------------

    def chat_stream_assembled(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
    ) -> Iterator[tuple[str, Any]]:
        started = time.monotonic()
        asked = self._ask(model, messages, tools, options, stream=True)
        with asked.response:
            done = yield from self._read(asked, model)
        yield ("done", {**done, "total_duration_ns": int((time.monotonic() - started) * 1e9)})

    def _read(self, asked: _Asked, model: str) -> Generator[tuple[str, Any], None, dict]:
        full = thinking = ""
        blocks: dict[int, dict] = {}
        arguments: dict[int, str] = {}  # of the calls, which arrive in pieces
        usage: dict = {}
        stop_reason: str | None = None
        understood = finished = False
        at, after = -1, ""  # the block being written, and the kind of the one before it
        try:
            for event in read_events(asked.response):
                understood = True
                etype = event.get("type")

                if etype == "error":
                    # The status is spent once a reply has begun, so a failure arrives as an
                    # event. It was skipped, and the reply just stopped.
                    raise refused_midway(
                        AnthropicError, "Anthropic", event.get("error"), model, full
                    )

                if etype == "content_block_start":
                    after = (blocks.get(at) or {}).get("type") or ""
                    at = event.get("index", at + 1)
                    blocks[at] = dict(event.get("content_block") or {})
                    if blocks[at].get("type") == "tool_use":
                        arguments[at] = ""

                elif etype == "content_block_delta" and at in blocks:
                    delta, block = event.get("delta") or {}, blocks[at]
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        text = delta.get("text") or ""
                        if text and full and not block.get("text") and after != "text":
                            # It thought in between: two passages, not one word run into the next.
                            text = "\n\n" + text
                        block["text"] = (block.get("text") or "") + (delta.get("text") or "")
                        full += text
                        if text:
                            yield ("delta", text)
                    elif dtype == "thinking_delta":
                        # Some hold no text: a sign of life while it thinks.
                        if thought := delta.get("thinking") or "":
                            gap = "\n\n" if thinking and not block.get("thinking") else ""
                            block["thinking"] = (block.get("thinking") or "") + thought
                            thinking += gap + thought
                            yield ("thinking", gap + thought)
                    elif dtype == "signature_delta":
                        block["signature"] = delta.get("signature") or ""
                    elif dtype == "input_json_delta" and at in arguments:
                        arguments[at] += delta.get("partial_json") or ""

                elif etype == "message_start":
                    usage |= (event.get("message") or {}).get("usage") or {}

                elif etype == "message_delta":
                    usage |= {k: v for k, v in (event.get("usage") or {}).items() if v is not None}
                    stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason

                elif etype == "message_stop":
                    finished = True
        except requests.RequestException as e:
            words, retry = explain_no_answer("Anthropic", e, began=True)
            raise AnthropicError(words, retry=retry) from e
        if not understood:
            raise AnthropicError(_NOT_ANTHROPIC, retry=False)

        tcs = []
        readable = True
        for n, text in arguments.items():
            args: Any = blocks[n].get("input") or {}
            try:
                args = json.loads(text) if text else args
            except json.JSONDecodeError:
                args = text  # not {}: the engine answers a call it can't read, unrun
            blocks[n]["input"] = args
            readable = readable and isinstance(args, dict)
            function = {"name": blocks[n].get("name", ""), "arguments": args}
            tcs.append({"id": blocks[n].get("id") or _make_tool_id(), "function": function})
        message = {"role": "assistant", "content": full, "thinking": thinking, "tool_calls": tcs}
        if finished and readable and stop_reason in _WHOLE:
            self._keep(asked, message, [blocks[n] for n in sorted(blocks)])
        done: dict[str, Any] = {
            "message": message,
            "eval_count": usage.get("output_tokens") or 0,
            "prompt_eval_count": usage.get("input_tokens") or 0,
            # Anthropic reports cached input separately from input_tokens, so
            # these are additional to prompt_eval_count, not a subset of it.
            "cache_read_count": usage.get("cache_read_input_tokens") or 0,
            "cache_write_count": usage.get("cache_creation_input_tokens") or 0,
            "stop_reason": stop_reason,
        }
        # Mark truncated when the model hit its output cap OR the stream ended
        # without a proper message_stop sentinel (connection died mid-response).
        if stop_reason == "max_tokens" or not finished:
            done["truncated"] = True
        return done

    def unload(self, model: str) -> None:
        """No-op — cloud providers manage their own resources."""
