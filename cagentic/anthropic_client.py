"""Anthropic Claude API client.

Exposes the same interface as OllamaClient so the engine can drive any
Claude model (claude-opus-4-8, claude-sonnet-4-6, claude-haiku-4-5, …)
without modification.

Message-format translation (Ollama ↔ Anthropic):
- system   : top-level ``system`` field, not inside the message list
- tool call: assistant content block  {"type":"tool_use","id":…,"name":…,"input":{…}}
- tool result: user content block     {"type":"tool_result","tool_use_id":…,"content":…}
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Iterator

import requests

from .openai_client import CloudError, explain_no_answer, refusal, refused_midway

_log = logging.getLogger(__name__)

# Anthropic requires an explicit max_tokens. 8192 was hard-coded and far below
# what current Claude models can emit, silently truncating long answers. Use a
# generous default and let callers override via options/config.
_DEFAULT_MAX_TOKENS = 32000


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

    def __init__(self, api_key: str, timeout: float = 600.0, prompt_cache: bool = True) -> None:
        self.api_key = api_key
        self.timeout = timeout
        # Prompt caching is on by default: an agent loop re-sends the system
        # prompt, ~120 tool schemas and the whole transcript on every single
        # step, and without breakpoints all of it is re-billed at full price.
        self.prompt_cache = prompt_cache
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
        system = ""
        # pending_ids maps tool name → [call_id, ...] FIFO so we can match
        # tool-result messages back to the corresponding tool_use id.
        pending: dict[str, list[str]] = {}
        raw: list[dict] = []

        for m in messages:
            role = m.get("role", "")
            content = m.get("content") or ""

            if role == "system":
                # Concatenate rather than overwrite — the engine may emit a
                # base prompt plus a per-session addendum, and dropping the
                # earlier one would silently lose context.
                system = (system + "\n" + content) if system else content
                continue

            if role == "assistant":
                tcs = m.get("tool_calls") or []
                if tcs:
                    blocks: list[dict] = []
                    if content:
                        blocks.append({"type": "text", "text": content})
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        cid = tc.get("id") or _make_tool_id()
                        name = fn.get("name", "")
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
                                "name": name,
                                "input": args,
                            }
                        )
                        pending.setdefault(name, []).append(cid)
                    raw.append({"role": "assistant", "content": blocks})
                elif content.strip():
                    # A message with only reasoning in it has nothing to send, and
                    # Anthropic refuses an empty one.
                    raw.append({"role": "assistant", "content": content})
                continue

            if role == "tool":
                name = m.get("name", "")
                queue = pending.get(name, [])
                if not queue:
                    # Orphan tool result — its originating tool_use was dropped
                    # during compaction. Fabricating an id here references a
                    # tool_use that doesn't exist, which Anthropic rejects with
                    # a 400. Skip the orphan instead.
                    _log.warning(
                        "dropping orphan tool result for %r with no matching tool_use", name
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

        return system, _merge_consecutive(raw)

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
        blocks = data.get("content") or []
        text = ""
        tcs = []
        for block in blocks:
            btype = block.get("type")
            if btype == "text":
                text += block.get("text", "")
            elif btype == "tool_use":
                tcs.append(
                    {
                        "id": block.get("id"),
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": block.get("input", {}),
                        },
                    }
                )
        msg: dict[str, Any] = {"role": "assistant", "content": text, "tool_calls": tcs}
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
        system, norm = self._convert_messages(messages)
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": self._resolve_max_tokens(options),
            "messages": norm,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = self._convert_tools(tools)
        if options and options.get("temperature") is not None and _accepts_sampling_params(model):
            body["temperature"] = options["temperature"]
        if stream:
            body["stream"] = True
        if self.prompt_cache:
            self._apply_cache_control(body)
        return body

    def _send(self, body: dict, *, stream: bool = False) -> requests.Response:
        """Post a request; the response is a good one, or an AnthropicError says why not."""
        try:
            r = self._session.post(_API_URL, json=body, stream=stream, timeout=self.timeout)
            if r.ok:
                return r
            with r:
                status, text, headers = r.status_code, r.text[:20_000], r.headers
        except requests.RequestException as e:
            words, retry = explain_no_answer("Anthropic", e)
            raise AnthropicError(words, retry=retry) from e
        raise refusal(AnthropicError, "Anthropic", status, text, body["model"], headers)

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
        body = self._build_body(model, messages, tools, options, stream=False)
        try:
            data = self._send(body).json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise AnthropicError(_NOT_ANTHROPIC, retry=False)
        return self._parse_response(data)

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
        body = self._build_body(model, messages, tools, options, stream=True)

        started = time.monotonic()
        full = ""
        tool_blocks: dict[str, dict] = {}  # tool_use_id -> {name, input_str}
        current_id: str | None = None
        in_tokens = 0
        out_tokens = 0
        cache_read = 0
        cache_write = 0
        stop_reason: str | None = None
        understood = saw_message_stop = False

        with self._send(body, stream=True) as r:
            try:
                for raw_line in r.iter_lines():
                    line = (
                        raw_line.decode("utf-8", "replace")
                        if isinstance(raw_line, bytes)
                        else raw_line
                    )
                    if not line.startswith("data:"):
                        continue  # the event's name; its data says it again
                    try:
                        event = json.loads(line[5:])
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    understood = True
                    etype = event.get("type")

                    if etype == "error":
                        # The status is spent once a reply has begun, so a failure arrives as an
                        # event. It was skipped, and the reply just stopped.
                        raise refused_midway(
                            AnthropicError, "Anthropic", event.get("error"), model, full
                        )

                    if etype == "content_block_start":
                        block = event.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            current_id = block["id"]
                            tool_blocks[current_id] = {
                                "name": block.get("name", ""),
                                "input_str": "",
                            }

                    elif etype == "content_block_delta":
                        delta = event.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta":
                            text = delta.get("text", "")
                            full += text
                            yield ("delta", text)
                        elif dtype == "input_json_delta" and current_id:
                            tool_blocks[current_id]["input_str"] += delta.get("partial_json", "")

                    elif etype == "content_block_stop":
                        current_id = None

                    elif etype == "message_delta":
                        usage = event.get("usage") or {}
                        out_tokens = usage.get("output_tokens", 0)
                        sr = (event.get("delta") or {}).get("stop_reason")
                        if sr:
                            stop_reason = sr

                    elif etype == "message_start":
                        usage = (event.get("message") or {}).get("usage") or {}
                        in_tokens = usage.get("input_tokens", 0)
                        cache_read = usage.get("cache_read_input_tokens", 0)
                        cache_write = usage.get("cache_creation_input_tokens", 0)

                    elif etype == "message_stop":
                        saw_message_stop = True
            except requests.RequestException as e:
                words, retry = explain_no_answer("Anthropic", e, began=True)
                raise AnthropicError(words, retry=retry) from e
        if not understood:
            raise AnthropicError(_NOT_ANTHROPIC, retry=False)

        tcs = []
        for cid, tb in tool_blocks.items():
            try:
                args = json.loads(tb["input_str"]) if tb["input_str"] else {}
            except json.JSONDecodeError:
                args = tb["input_str"]  # not {}: the engine answers a call it can't read, unrun
            tcs.append(
                {
                    "id": cid,
                    "function": {"name": tb["name"], "arguments": args},
                }
            )

        # Mark truncated when the model hit its output cap OR the stream ended
        # without a proper message_stop sentinel (connection died mid-response).
        truncated = stop_reason == "max_tokens" or not saw_message_stop

        done: dict[str, Any] = {
            "message": {
                "role": "assistant",
                "content": full,
                "tool_calls": tcs,
            },
            "eval_count": out_tokens,
            "prompt_eval_count": in_tokens,
            "total_duration_ns": int((time.monotonic() - started) * 1e9),
            # Anthropic reports cached input separately from input_tokens, so
            # these are additional to prompt_eval_count, not a subset of it.
            "cache_read_count": cache_read,
            "cache_write_count": cache_write,
            "stop_reason": stop_reason,
        }
        if truncated:
            done["truncated"] = True
        yield ("done", done)

    def unload(self, model: str) -> None:
        """No-op — cloud providers manage their own resources."""
