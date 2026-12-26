"""Anthropic and OpenAI, played on this computer and as strict as their documentation.

There are no keys in the tests, and a stand-in that takes everything proves nothing: Cagentic sent
`temperature` to models that refuse it and dropped pictures without a word, and every test was
green. Each request is checked here by the rules the services publish (platform.claude.com/docs,
developers.openai.com and OpenAI's openapi.yaml, read on 26 December 2026) and refused in the
service's words when it breaks one.

    with CloudServices() as cloud:
        cloud.replies = [[think("Let me look."), call("read_file", path="a.txt")], [say("Done.")]]
        client = cloud.anthropic()

Run as a program it serves the whole app: python tests/cloud_services.py --port 19231
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

KEY = "test-key"

# ---- what a reply is made of -----------------------------------------------------------------


def say(text: str) -> tuple:
    return ("say", text)


def think(text: str) -> tuple:
    return ("think", text)


def redacted() -> tuple:
    return ("redacted",)


def call(name: str, _id: str = "", **args: Any) -> tuple:
    return ("call", name, args, _id)


def raw_call(name: str, arguments: str) -> tuple:
    """A call whose arguments are not what they should be."""
    return ("call", name, arguments, "")


def wait(seconds: float) -> tuple:
    return ("wait", seconds)


def refuse(category: str | None = "cyber", explanation: str = "") -> tuple:
    return ("refuse", category, explanation)


def stop(reason: str) -> tuple:
    """End the reply with this stop reason instead of the ordinary one."""
    return ("stop", reason)


def cut() -> tuple:
    """The connection goes in the middle of the reply."""
    return ("cut",)


def vanish() -> tuple:
    """The connection goes before there is any reply."""
    return ("vanish",)


def fail(status: int, kind: str, message: str, code: str = "", **headers: str) -> tuple:
    """The request is answered with an error."""
    return ("fail", status, kind, message, code, headers)


def fail_in_stream(kind: str, message: str) -> tuple:
    return ("fail_in_stream", kind, message)


def picture(kind: str, width: int = 40) -> str:
    """The beginning of a picture, which is all that is looked at here, in base64."""
    size = width.to_bytes(4, "big") + (30).to_bytes(4, "big")
    starts = {
        "png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + size,
        "jpeg": b"\xff\xd8\xff\xe0\x00\x10JFIF",
        "webp": b"RIFF\x24\x00\x00\x00WEBPVP8 ",
        "gif": b"GIF89a",
    }
    return base64.b64encode(starts[kind] + bytes(120)).decode()


class Refused(Exception):
    def __init__(self, status: int, kind: str, message: str, param: str = "", code: str = ""):
        super().__init__(message)
        self.status, self.kind, self.message = status, kind, message
        self.param, self.code, self.headers = param, code, {}


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _picture_kind(data: bytes) -> str:
    for start, kind in (
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF8", "image/gif"),
    ):
        if data.startswith(start):
            return kind
    return "image/webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else ""


# ---- Anthropic -------------------------------------------------------------------------------

_ALL = ("low", "medium", "high", "xhigh", "max")


class _Claude:
    def __init__(self, thinking, on=True, efforts=_ALL, output=128000, window=1_000_000, **more):
        self.thinking, self.on, self.efforts = set(thinking.split()), on, efforts
        self.output, self.window = output, window
        self.checks_prefix = more.get("checks_prefix", False)
        self.sampling = more.get("sampling", False)
        self.off_up_to_high = more.get("off_up_to_high", False)


CLAUDE = {
    "claude-fable-5-2": _Claude("adaptive", checks_prefix=True),
    "claude-opus-5-6": _Claude("adaptive", checks_prefix=True),
    "claude-sonnet-5-6": _Claude("adaptive", checks_prefix=True),
    "claude-opus-5-5": _Claude("adaptive", checks_prefix=True),
    "claude-sonnet-5-5": _Claude("adaptive between_tools", checks_prefix=True, off_up_to_high=True),
    "claude-haiku-5-5": _Claude("adaptive disabled", checks_prefix=True, off_up_to_high=True),
    "claude-opus-5": _Claude("adaptive disabled", off_up_to_high=True),
    "claude-sonnet-5": _Claude("adaptive disabled"),
    "claude-opus-4-8": _Claude("adaptive disabled", on=False),
    "claude-opus-4-7": _Claude("adaptive disabled", on=False),
    "claude-opus-4-6": _Claude(
        "adaptive disabled enabled", False, ("low", "medium", "high", "max"), sampling=True
    ),
    "claude-sonnet-4-6": _Claude(
        "adaptive disabled enabled", False, ("low", "medium", "high", "max"), sampling=True
    ),
    "claude-opus-4-5-20251101": _Claude(
        "disabled enabled", False, _ALL[:3], 64000, 200_000, sampling=True
    ),
    "claude-haiku-4-5-20251001": _Claude(
        "disabled enabled", False, (), 64000, 200_000, sampling=True
    ),
}
_ALIASES = {
    "claude-haiku-4-5": "claude-haiku-4-5-20251001",
    "claude-opus-4-5": "claude-opus-4-5-20251101",
}

_ANTHROPIC_FIELDS = {
    "model", "max_tokens", "messages", "system", "tools", "tool_choice", "temperature", "top_p",
    "top_k", "stop_sequences", "stream", "thinking", "output_config", "metadata", "cache_control",
    "service_tier", "inference_geo", "speed", "container",
}  # fmt: skip


def _bad(message: str) -> Refused:
    return Refused(400, "invalid_request_error", message)


def _without_cache(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_cache(v) for k, v in value.items() if k != "cache_control"}
    return [_without_cache(v) for v in value] if isinstance(value, list) else value


_THINKING = ("thinking", "redacted_thinking")


class _Anthropic:
    """The rules of POST /v1/messages."""

    def __init__(self, body: dict) -> None:
        self.body = body
        name = str(body.get("model") or "")
        self.model = _ALIASES.get(name, name)
        if extra := sorted(set(body) - _ANTHROPIC_FIELDS):
            raise _bad(f"{extra[0]}: Extra inputs are not permitted")
        if self.model not in CLAUDE:
            raise Refused(404, "not_found_error", f"model: {name}")
        self.rules = CLAUDE[self.model]
        self._limits()
        self._thinking()
        self._tools()
        self._cache_marks()
        self._messages()

    def _limits(self) -> None:
        asked = self.body.get("max_tokens")
        if asked is None:
            raise _bad("max_tokens: Field required")
        if not isinstance(asked, int) or asked < 1:
            raise _bad("max_tokens: Input should be greater than or equal to 1")
        if asked > self.rules.output:
            raise _bad(
                f"max_tokens: {asked} > {self.rules.output}, which is the maximum allowed number "
                f"of output tokens for {self.model}"
            )

    def _thinking(self) -> None:
        rules, body = self.rules, self.body
        effort = (body.get("output_config") or {}).get("effort")
        if effort and not rules.efforts:
            raise _bad("This model does not support the effort parameter.")
        if effort and effort not in rules.efforts:
            raise _bad(f"output_config.effort '{effort}' is not supported on this model.")
        asked = body.get("thinking") or {}
        kind = asked.get("type")
        self.on = rules.on if not kind else kind in ("adaptive", "enabled")
        old = "enabled" in rules.thinking and "adaptive" not in rules.thinking
        self.display = asked.get("display") or (
            "summarized" if old or self.model.endswith("4-6") else "omitted"
        )
        if kind and kind not in rules.thinking:
            if kind == "adaptive":
                raise _bad("adaptive thinking is not supported on this model")
            raise _bad(
                f'"thinking.type.{kind}" is not supported for this model. Use '
                '"thinking.type.adaptive" and "output_config.effort" to control thinking behavior.'
            )
        if kind in ("disabled", "between_tools"):
            if set(asked) - {"type"}:
                raise _bad(f"thinking.{kind}.display: Extra inputs are not permitted")
            if rules.off_up_to_high and effort in ("xhigh", "max"):
                raise _bad(
                    f"output_config.effort '{effort}' is not supported when thinking is disabled on "
                    "this model. Use effort 'high' or below, or enable thinking."
                )
        if kind == "enabled":
            budget = asked.get("budget_tokens")
            if not isinstance(budget, int) or budget < 1024:
                raise _bad(
                    "thinking.enabled.budget_tokens: Input should be greater than or equal to 1024"
                )
            if budget >= body["max_tokens"]:
                raise _bad("`max_tokens` must be greater than `thinking.budget_tokens`.")
        elif "budget_tokens" in asked:
            raise _bad(f"thinking.{kind}.budget_tokens: Extra inputs are not permitted")
        heat = body.get("temperature")
        if heat is not None and heat != 1:
            if not rules.sampling:
                raise _bad("`temperature` is deprecated for this model.")
            if self.on:
                raise _bad("`temperature` may only be set to 1 when thinking is enabled.")
            if not 0 <= heat <= 1:
                raise _bad("temperature: range: 0..1")

    def _tools(self) -> None:
        for i, tool in enumerate(self.body.get("tools") or []):
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", tool.get("name") or ""):
                raise _bad(
                    f"tools.{i}.custom.name: String should match pattern '^[a-zA-Z0-9_-]{{1,128}}$'"
                )
            if (tool.get("input_schema") or {}).get("type") != "object":
                raise _bad(f"tools.{i}.custom.input_schema.type: Field required")

    def _cache_marks(self) -> None:
        marks = 0

        def look(value: Any) -> None:
            nonlocal marks
            if isinstance(value, dict):
                if "cache_control" in value:
                    marks += 1
                    if value.get("type") == "text" and not value.get("text"):
                        raise _bad("cache_control cannot be set for empty text blocks")
                    if value.get("type") in _THINKING:
                        raise _bad("thinking.cache_control: Extra inputs are not permitted")
                for inner in value.values():
                    look(inner)
            elif isinstance(value, list):
                for inner in value:
                    look(inner)

        look(self.body)
        if marks > 4:
            raise _bad(f"A maximum of 4 blocks with cache_control may be provided. Found {marks}.")

    def _messages(self) -> None:
        messages = self.body.get("messages") or []
        if not messages:
            raise _bad("messages: at least one message is required")
        if messages[0].get("role") != "user":
            raise _bad('messages: first message must use the "user" role')
        seen: set[str] = set()
        waiting: list[str] = []
        self.pictures = 0
        for n, message in enumerate(messages):
            role, content = message.get("role"), message.get("content")
            if set(message) - {"role", "content"}:
                extra = sorted(set(message) - {"role", "content"})[0]
                raise _bad(f"messages.{n}.{extra}: Extra inputs are not permitted")
            if role not in ("user", "assistant"):
                raise _bad(f"messages.{n}.role: Input should be 'user' or 'assistant'")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            if not blocks:
                raise _bad(f"messages.{n}: all messages must have non-empty content")
            answers = [b["tool_use_id"] for b in blocks if b.get("type") == "tool_result"]
            if waiting:
                first = [b.get("type") for b in blocks[: len(answers)]]
                missing = [i for i in waiting if i not in answers]
                if role != "user" or missing or set(first) - {"tool_result"}:
                    raise _bad(
                        f"messages.{n - 1}: `tool_use` ids were found without `tool_result` blocks "
                        f"immediately after: {', '.join(missing or waiting)}. Each `tool_use` block "
                        "must have a corresponding `tool_result` block in the next message."
                    )
            for i, block in enumerate(blocks):
                self._block(n, i, role, block)
                if block.get("type") == "tool_result" and block["tool_use_id"] not in waiting:
                    raise _bad(
                        f"messages.{n}.content.{i}: unexpected `tool_use_id` found in `tool_result` "
                        f"blocks: {block['tool_use_id']}. Each `tool_result` block must have a "
                        "corresponding `tool_use` block in the previous message."
                    )
            if len(set(answers)) != len(answers):
                raise _bad(f"messages.{n}: each tool_use must have a single result")
            waiting = [b["id"] for b in blocks if b.get("type") == "tool_use"]
            if seen & set(waiting) or len(set(waiting)) != len(waiting):
                raise _bad(f"messages.{n}: `tool_use` ids must be unique")
            seen |= set(waiting)
        if messages[-1]["role"] == "assistant":
            raise _bad(
                "This model does not support assistant message prefill. The conversation must end "
                "with a user message."
            )
        self._signatures(messages)

    def _block(self, n: int, i: int, role: str, block: dict) -> None:
        where, kind = f"messages.{n}.content.{i}", block.get("type")
        if kind == "text":
            if not (block.get("text") or "").strip():
                raise _bad("messages: text content blocks must contain non-whitespace text")
        elif kind == "tool_use":
            if role != "assistant":
                raise _bad(f"{where}: `tool_use` blocks can only be in `assistant` messages")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", block.get("id") or ""):
                raise _bad(f"{where}.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'")
            if not 1 <= len(block.get("name") or "") <= 200:
                raise _bad(f"{where}.tool_use.name: String should have at least 1 character")
            if not isinstance(block.get("input"), dict):
                raise _bad(f"{where}.tool_use.input: Input should be a valid dictionary")
        elif kind == "tool_result":
            inner = block.get("content")
            for j, part in enumerate(inner if isinstance(inner, list) else []):
                self._block(n, j, role, part)
        elif kind == "image":
            source = block.get("source") or {}
            if source.get("media_type") not in (
                "image/jpeg",
                "image/png",
                "image/gif",
                "image/webp",
            ):
                raise _bad(
                    f"{where}.image.source.base64.media_type: Input should be 'image/jpeg', "
                    "'image/png', 'image/gif' or 'image/webp'"
                )
            data = source.get("data") or ""
            if len(data) > 10 * 1024 * 1024:
                raise _bad(
                    f"{where}.image.source.base64: image exceeds 10 MB maximum: {len(data)} bytes > "
                    "10485760 bytes"
                )
            if _picture_kind(base64.b64decode(data)) != source["media_type"]:
                raise _bad(
                    f"{where}.image.source.base64.data: The image was specified using the "
                    f"{source['media_type']} media type, but the image appears to be another one"
                )
            raw = base64.b64decode(data)
            if raw.startswith(b"\x89PNG") and int.from_bytes(raw[16:20], "big") > 8000:
                raise _bad(
                    f"{where}.image.source.base64.data: At least one of the image dimensions exceed "
                    "max allowed size: 8000 pixels"
                )
            self.pictures += 1
        elif kind in _THINKING:
            if role != "assistant":
                raise _bad(
                    f"messages.{n}.content: thinking blocks may only be in `assistant` messages"
                )
        else:
            raise _bad(f"{where}: Input tag '{kind}' found using 'type' does not match any tag")

    # A block is valid where it was made: after the same system prompt, tools and messages, and
    # with an unbroken run of thinking before it.

    def _before(self, n: int, i: int) -> tuple[str, list[str]]:
        body, thoughts, messages = self.body, [], []
        for m, message in enumerate(body["messages"][: n + 1]):
            blocks = message["content"]
            blocks = [{"type": "text", "text": blocks}] if isinstance(blocks, str) else blocks
            blocks = blocks[:i] if m == n else blocks
            thoughts += [_digest(_without_cache(b)) for b in blocks if b.get("type") in _THINKING]
            kept = [_without_cache(b) for b in blocks if b.get("type") not in _THINKING]
            messages.append([message["role"], kept])
        before = [_without_cache(body.get("system")), _without_cache(body.get("tools")), messages]
        return _digest(before), thoughts

    def _signatures(self, messages: list[dict]) -> None:
        for n, message in enumerate(messages):
            for i, block in enumerate(
                message["content"] if isinstance(message["content"], list) else []
            ):
                if block.get("type") not in _THINKING:
                    continue
                where = f"messages.{n}.content.{i}"
                signature = (
                    block.get("signature") if block["type"] == "thinking" else block.get("data")
                )
                if not signature:
                    raise _bad(f"{where}.thinking.signature: Field required")
                try:
                    made = json.loads(base64.b64decode(signature))
                except ValueError:
                    raise _bad(f"{where}: Invalid `signature` in `thinking` block") from None
                if made["model"] != self.model:
                    continue  # the service drops what this model can't read
                if made["text"] != _digest(block.get("thinking", "")):
                    raise _bad(
                        f"{where}: `thinking` or `redacted_thinking` blocks in the latest assistant "
                        "message cannot be modified. These blocks must remain as they were in the "
                        "original response."
                    )
                before, thoughts = self._before(n, i)
                run = made["run"][len(made["run"]) - len(thoughts) :] if thoughts else []
                if self.rules.checks_prefix and (made["before"] != before or run != thoughts):
                    raise _bad(
                        f"{where}: Invalid `signature` in `thinking` block. The block is bound to a "
                        "different conversation. Remove the block, or set `thinking.block_binding."
                        'prefix_mismatch_behavior` to "drop_block".'
                    )

    def sign(self, so_far: list[dict], text: str) -> str:
        """The signature of a block that follows *so_far* in the reply to this request."""
        then = dict(
            self.body, messages=[*self.body["messages"], {"role": "assistant", "content": so_far}]
        )
        asked, self.body = self.body, then
        before, run = self._before(len(then["messages"]) - 1, len(so_far))
        self.body = asked
        made = {"model": self.model, "before": before, "run": run, "text": _digest(text)}
        return base64.b64encode(json.dumps(made).encode()).decode()


# ---- OpenAI ----------------------------------------------------------------------------------


class _Gpt:
    def __init__(self, efforts: str = "", default: str = "", chat_tools: str = "always") -> None:
        self.efforts, self.default, self.chat_tools = efforts.split(), default, chat_tools


GPT = {
    "gpt-6.3-astra": _Gpt("low medium high xhigh max", "medium", "never"),
    "gpt-6.2-sol": _Gpt("low medium high xhigh max", "medium", "never"),
    "gpt-6.1-terra": _Gpt("none low medium high xhigh max", "medium", "never"),
    "gpt-6-luna": _Gpt("none low medium high xhigh max", "medium", "without reasoning"),
    "gpt-5.6-sol": _Gpt("none low medium high xhigh max", "medium", "without reasoning"),
    "gpt-5.4": _Gpt("none low medium high xhigh", "none", "without reasoning"),
    "gpt-4o": _Gpt(),
}
_NAME = r"[a-zA-Z0-9_-]+"


def _no(message: str, param: str = "", code: str = "", status: int = 400) -> Refused:
    return Refused(status, "invalid_request_error", message, param, code)


class _OpenAI:
    """The rules of POST /v1/chat/completions and POST /v1/responses."""

    def __init__(self, body: dict, path: str, services: CloudServices) -> None:
        self.body, self.services = body, services
        self.model = str(body.get("model") or "")
        self.responses = path.endswith("/responses")
        if self.model not in GPT:
            raise _no(
                f"The model `{self.model}` does not exist or you do not have access to it.",
                code="model_not_found",
                status=404,
            )
        self.rules = GPT[self.model]
        self.pictures = 0
        self._settings()
        self._tools()
        self._input() if self.responses else self._messages()

    def _settings(self) -> None:
        body, rules = self.body, self.rules
        reasoning = body.get("reasoning") or {}
        effort = reasoning.get("effort") if self.responses else body.get("reasoning_effort")
        name = "reasoning.effort" if self.responses else "reasoning_effort"
        if effort and not rules.efforts:
            raise _no(
                f"Unsupported parameter: '{name}' is not supported with this model.",
                name,
                "unsupported_parameter",
            )
        if effort and effort not in rules.efforts:
            raise _no(
                f"Unsupported value: '{effort}' is not supported with the '{self.model}' model. "
                f"Supported values are: {', '.join(rules.efforts)}.",
                name,
                "unsupported_value",
            )
        self.effort = effort or rules.default
        if reasoning.get("summary"):
            if not rules.efforts:
                raise _no(
                    "Unsupported parameter: 'reasoning.summary' is not supported with this model.",
                    "reasoning.summary",
                    "unsupported_parameter",
                )
            if not self.services.verified:
                raise _no(
                    "Your organization must be verified to generate reasoning summaries. Please go "
                    "to: https://platform.openai.com/settings/organization/general and click on "
                    "Verify Organization.",
                    "reasoning.summary",
                    "unsupported_value",
                )
        if "reasoning.encrypted_content" in (body.get("include") or []) and not rules.efforts:
            raise _no("Encrypted content is not supported with this model.", "include")
        if body.get("temperature") not in (None, 1) and self.effort not in ("", "none"):
            raise _no(
                "Unsupported parameter: 'temperature' is not supported with this model.",
                "temperature",
                "unsupported_parameter",
            )
        if "max_tokens" in body and (self.responses or rules.efforts):
            raise _no(
                "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
                "max_tokens",
                "unsupported_parameter",
            )
        known = {
            "model",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "stream",
            "stream_options",
            "store",
            "prompt_cache_key",
            "metadata",
            "parallel_tool_calls",
        }
        known |= (
            {
                "input",
                "instructions",
                "reasoning",
                "include",
                "max_output_tokens",
                "text",
                "truncation",
            }
            if self.responses
            else {
                "messages",
                "reasoning_effort",
                "max_tokens",
                "max_completion_tokens",
                "verbosity",
            }
        )
        if extra := sorted(set(body) - known):
            raise _no(f"Unknown parameter: '{extra[0]}'.", extra[0], "unknown_parameter")

    def _tools(self) -> None:
        for i, tool in enumerate(self.body.get("tools") or []):
            if self.responses and "function" in tool:
                raise _no(
                    f"Missing required parameter: 'tools[{i}].name'.",
                    f"tools[{i}].name",
                    "missing_required_parameter",
                )
            name = tool.get("name") if self.responses else (tool.get("function") or {}).get("name")
            if not re.fullmatch(_NAME, name or ""):
                raise _no(
                    f"Invalid 'tools[{i}].name': string does not match pattern. Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                    f"tools[{i}].name",
                    "invalid_value",
                )
        if self.responses or not self.body.get("tools") or self.rules.chat_tools == "always":
            return
        if self.rules.chat_tools == "never" or self.effort != "none":
            raise _no(
                f"Function tools with reasoning_effort are not supported for {self.model} in "
                "/v1/chat/completions. To use function tools, use /v1/responses or set "
                "reasoning_effort to 'none'.",
                "reasoning_effort",
            )

    def _picture(self, url: str) -> None:
        head, _, data = url.partition(",")
        kind = head.removeprefix("data:").removesuffix(";base64")
        if not head.startswith("data:") or _picture_kind(base64.b64decode(data)) != kind:
            raise _no(
                "You uploaded an unsupported image. Please make sure your image has of one the following formats: ['png', 'jpeg', 'gif', 'webp'].",
                code="invalid_image_format",
            )
        self.pictures += 1

    def _messages(self) -> None:
        waiting: list[str] = []
        for n, m in enumerate(self.body.get("messages") or []):
            role = m.get("role")
            if role == "tool":
                if m.get("tool_call_id") not in waiting:
                    raise _no(
                        "Invalid parameter: messages with role 'tool' must be a response to a preceeding message with 'tool_calls'.",
                        f"messages.[{n}].role",
                    )
                waiting.remove(m["tool_call_id"])
                if not isinstance(m.get("content"), str):
                    raise _no(
                        f"Invalid type for 'messages[{n}].content'.", f"messages[{n}].content"
                    )
                continue
            if waiting:
                raise _no(
                    "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'. The following tool_call_ids did not have response messages: "
                    + ", ".join(waiting),
                    "messages",
                )
            if role not in ("system", "developer", "user", "assistant"):
                raise _no(f"Invalid value: '{role}'.", f"messages[{n}].role", "invalid_value")
            if extra := sorted(set(m) - {"role", "content", "tool_calls", "name", "refusal"}):
                raise _no(
                    f"Unknown parameter: 'messages[{n}].{extra[0]}'.",
                    f"messages[{n}].{extra[0]}",
                    "unknown_parameter",
                )
            for part in m["content"] if isinstance(m.get("content"), list) else []:
                if part.get("type") == "image_url":
                    self._picture(part["image_url"]["url"])
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                if not re.fullmatch(_NAME, fn.get("name") or ""):
                    raise _no(
                        f"Invalid 'messages[{n}].tool_calls[{i}].function.name': string does not match pattern. Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                        code="invalid_value",
                    )
                if not isinstance(fn.get("arguments"), str):
                    raise _no(
                        f"Invalid type for 'messages[{n}].tool_calls[{i}].function.arguments': expected a string."
                    )
                waiting.append(tc["id"])
        if waiting:
            raise _no(
                "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'. The following tool_call_ids did not have response messages: "
                + ", ".join(waiting),
                "messages",
            )

    def _input(self) -> None:
        items = self.body.get("input")
        items = [{"role": "user", "content": items}] if isinstance(items, str) else items or []
        if not items:
            raise _no("One of 'input', 'previous_response_id' or 'conversation' must be provided.")
        calls = [i["call_id"] for i in items if i.get("type") == "function_call"]
        answers = [i["call_id"] for i in items if i.get("type") == "function_call_output"]
        for cid in answers:
            if cid not in calls:
                raise _no(
                    f"No tool call found for function call output with call_id {cid}.", "input"
                )
        for cid in calls:
            if cid not in answers:
                raise _no(f"No tool output found for function call {cid}.", "input")
        for n, item in enumerate(items):
            kind = item.get("type") or "message"
            if kind == "reasoning":
                if not item.get("encrypted_content"):
                    raise _no(
                        f"Item with id '{item.get('id')}' not found. Items are not persisted when `store` is set to false. Try again with `store` set to true, or remove this item from your input.",
                        "input",
                        status=404,
                    )
                if item["encrypted_content"] != "sealed:" + str(item.get("id")):
                    raise _no(
                        "The encrypted content could not be verified.",
                        code="invalid_encrypted_content",
                    )
                after = items[n + 1] if n + 1 < len(items) else {}
                if after.get("type") not in ("reasoning", "function_call", "message"):
                    raise _no(
                        f"Item '{item['id']}' of type 'reasoning' was provided without its required following item.",
                        "input",
                    )
            elif kind == "function_call":
                if not re.fullmatch(_NAME, item.get("name") or ""):
                    raise _no(
                        f"Invalid 'input[{n}].name': string does not match pattern. Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                        f"input[{n}].name",
                        "invalid_value",
                    )
                if not isinstance(item.get("arguments"), str):
                    raise _no(f"Invalid type for 'input[{n}].arguments': expected a string.")
                if len(item["call_id"]) > 64:
                    raise _no(
                        f"Invalid 'input[{n}].call_id': string too long.",
                        f"input[{n}].call_id",
                        "string_above_max_length",
                    )
            elif kind in ("message", "function_call_output"):
                content = item.get("output" if kind != "message" else "content")
                for part in content if isinstance(content, list) else []:
                    allowed = (
                        ("output_text", "refusal")
                        if item.get("role") == "assistant"
                        else ("input_text", "input_image")
                    )
                    if part.get("type") not in allowed:
                        raise _no(
                            f"Invalid value: '{part.get('type')}'. Supported values are: {allowed}.",
                            f"input[{n}].content",
                            "invalid_value",
                        )
                    if part["type"] == "input_image":
                        self._picture(part["image_url"])
            else:
                raise _no(f"Invalid value: '{kind}'.", f"input[{n}]", "invalid_value")


# ---- the server ------------------------------------------------------------------------------


class CloudServices:
    """Both services on one port. *replies* are given out in order; with none left, *otherwise*."""

    def __init__(self, port: int = 0) -> None:
        self.replies: list[list[tuple]] = []
        self.otherwise: Callable[[dict], list[tuple]] = lambda _body: [say("Hello.")]
        self.asked: list[dict] = []  # the bodies, in order
        self.paths: list[str] = []
        self.refusals: list[str] = []  # what was wrong with a request, in the service's words
        self.pages: dict[str, dict] = {}  # what a program of one's own says at other addresses
        self.verified = True  # an OpenAI organisation that may have summaries of the reasoning
        self.declines = ""  # what the safety check lets nobody say, wherever in a request it is
        self.usage = {"input": 1200, "output": 34, "read": 0, "written": 0}
        self._counter = 0
        services = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:
                services._list(self)

            def do_POST(self) -> None:
                services._answer(self)

        class Server(ThreadingHTTPServer):
            def handle_error(self, *_args: Any) -> None:
                pass  # a client that hung up, or a reply that was cut on purpose

        self._server = Server(("127.0.0.1", port), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> CloudServices:
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    # -- the clients that talk to it --

    def anthropic(self, **options: Any) -> Any:
        from cagentic import anthropic_client

        anthropic_client._API_URL = f"{self.url}/v1/messages"
        return anthropic_client.AnthropicClient(KEY, timeout=10, **options)

    def openai(self) -> Any:
        """OpenAI itself, as far as the client can tell."""
        from cagentic.openai_client import OpenAIClient

        class OpenAI(OpenAIClient):
            _service = "OpenAI"  # type: ignore[assignment]

        return OpenAI(KEY, base_url=f"{self.url}/v1", timeout=10)

    def compatible(self) -> Any:
        """A service of another name that speaks the same way."""
        from cagentic.openai_client import OpenAIClient

        return OpenAIClient(KEY, base_url=f"{self.url}/v1", timeout=10)

    # -- answering --

    def _id(self, start: str) -> str:
        self._counter += 1
        return f"{start}_{self._counter:04d}"

    def _list(self, handler: BaseHTTPRequestHandler) -> None:
        if handler.path in self.pages:
            self._json(handler, 200, self.pages[handler.path])
            return
        claude = "anthropic-version" in handler.headers
        shown = handler.headers.get("x-api-key" if claude else "Authorization") or ""
        if shown.removeprefix("Bearer ") != KEY:
            error = {"message": "Incorrect API key provided", "type": "invalid_request_error"}
            self._json(handler, 401, {"error": error})
            return
        names = CLAUDE if claude else GPT
        data = [{"id": n, "object": "model", "type": "model", "display_name": n} for n in names]
        for row in data if claude else []:  # OpenAI doesn't say
            row["max_input_tokens"] = 200_000 if "-4-5" in row["id"] else 1_000_000
        self._json(handler, 200, {"data": data, "has_more": False})

    def _json(self, handler: Any, status: int, data: dict, headers: dict | None = None) -> None:
        raw = json.dumps(data).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(raw)))
        for name, value in (headers or {}).items():
            handler.send_header(name.replace("_", "-"), value)
        handler.end_headers()
        handler.wfile.write(raw)

    def _answer(self, handler: Any) -> None:
        body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
        path = handler.path
        claude = path.endswith("/messages")
        try:
            if claude and handler.headers.get("x-api-key") != KEY:
                raise Refused(401, "authentication_error", "invalid x-api-key")
            if not claude and handler.headers.get("Authorization") != f"Bearer {KEY}":
                raise _no(
                    "Incorrect API key provided: test****ey. You can find your API key at https://platform.openai.com/account/api-keys.",
                    code="invalid_api_key",
                    status=401,
                )
            try:
                json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            except ValueError as exc:  # Python reads half an emoji and NaN, the services don't
                raise _bad(f"The request body is not valid JSON: {exc}"[:80]) from None
            self.asked.append(body)
            self.paths.append(path)
            request = _Anthropic(body) if claude else _OpenAI(body, path, self)
        except Refused as no:
            self.refusals.append(no.message)
            self._json(handler, no.status, self._error(claude, no))
            return
        if self.declines and self.declines in json.dumps(body, ensure_ascii=False):
            why = "This request was declined because it could enable cyber harm."
            reply = [refuse("cyber", why)]
            if not claude:
                reply = [fail(400, "invalid_request_error", why, "cyber_policy")]
        else:
            reply = self.replies.pop(0) if self.replies else self.otherwise(body)
        for piece in reply:
            if piece[0] == "wait":
                time.sleep(piece[1])
            elif piece[0] == "vanish":
                handler.close_connection = True
                handler.connection.close()
                return
            elif piece[0] == "fail":
                _, status, kind, message, code, headers = piece
                no = Refused(status, kind, message, code=code)
                self._json(handler, status, self._error(claude, no), headers)
                return
            else:
                break
        write = _AnthropicReply if claude else _ResponsesReply if request.responses else _ChatReply
        try:
            write(self, request, handler).send(reply)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _error(self, claude: bool, no: Refused) -> dict:
        if claude:
            error: dict = {"type": no.kind, "message": no.message}
            if no.code:
                error["details"] = {"error_code": no.code}
            return {"type": "error", "error": error, "request_id": "req_test"}
        return {
            "error": {
                "message": no.message,
                "type": no.kind,
                "param": no.param or None,
                "code": no.code or None,
            }
        }


class _Reply:
    """One reply, streamed or whole."""

    def __init__(self, services: CloudServices, request: Any, handler: Any) -> None:
        self.services, self.request, self.handler = services, request, handler
        self.streamed = bool(request.body.get("stream"))
        self.dropped = False

    def open(self) -> None:
        if self.streamed:
            self.handler.send_response(200)
            self.handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.handler.send_header("Transfer-Encoding", "chunked")
            self.handler.end_headers()

    def event(self, data: Any, name: str = "") -> None:
        if not self.streamed:
            return
        text = data if isinstance(data, str) else json.dumps(data)
        raw = (f"event: {name}\n" if name else "") + f"data: {text}\n\n"
        chunk = raw.encode()
        self.handler.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.handler.wfile.flush()

    def close(self) -> None:
        if self.streamed:
            self.handler.wfile.write(b"0\r\n\r\n")

    def drop(self) -> None:
        self.dropped = True
        self.handler.close_connection = True
        self.handler.connection.close()

    @staticmethod
    def parts(text: str) -> list[str]:
        return re.findall(r"\S+\s*|\s+", text) or [""]


class _AnthropicReply(_Reply):
    def send(self, reply: list[tuple]) -> None:
        request, usage = self.request, self.services.usage
        self.open()
        counts = {
            "input_tokens": usage["input"],
            "cache_read_input_tokens": usage["read"],
            "cache_creation_input_tokens": usage["written"],
            "output_tokens": 1,
        }
        head = {
            "id": self.services._id("msg"), "type": "message", "role": "assistant",
            "model": request.model, "content": [], "stop_reason": None, "stop_sequence": None,
        }  # fmt: skip
        self.event({"type": "message_start", "message": {**head, "usage": counts}}, "message_start")
        self.event({"type": "ping"}, "ping")
        blocks: list[dict] = []
        reason, details = "end_turn", None
        for piece in reply:
            kind = piece[0]
            if kind == "wait":
                time.sleep(piece[1])
            elif kind == "say":
                self.block(blocks, {"type": "text", "text": ""}, "text", "text_delta", piece[1])
            elif kind == "think" and request.on:
                shown = piece[1] if request.display == "summarized" else ""
                start = {"type": "thinking", "thinking": "", "signature": ""}
                signature = request.sign(blocks, shown)
                self.block(blocks, start, "thinking", "thinking_delta", shown, signature)
            elif kind == "redacted" and request.on:
                block = {"type": "redacted_thinking", "data": request.sign(blocks, "")}
                self.block(blocks, block, "", "", "")
            elif kind == "call":
                _, name, args, cid = piece
                start = {
                    "type": "tool_use",
                    "id": cid or self.services._id("toolu"),
                    "name": name,
                    "input": {},
                }
                text = args if isinstance(args, str) else json.dumps(args)
                self.block(blocks, start, "input", "input_json_delta", text)
                reason = "tool_use"
            elif kind == "refuse":
                reason = "refusal"
                details = {"type": "refusal", "category": piece[1], "explanation": piece[2] or None}
            elif kind == "stop":
                reason = piece[1]
            elif kind == "cut":
                self.drop()
                return
            elif kind == "fail_in_stream":
                error = {"type": "error", "error": {"type": piece[1], "message": piece[2]}}
                self.event(error, "error")
                self.close()
                return
        end = {"stop_reason": reason, "stop_sequence": None, "stop_details": details}
        counts["output_tokens"] = usage["output"]
        self.event({"type": "message_delta", "delta": end, "usage": counts}, "message_delta")
        self.event({"type": "message_stop"}, "message_stop")
        self.close()
        if not self.streamed:
            whole = {**head, "content": blocks, **end, "usage": counts}
            self.services._json(self.handler, 200, whole)

    def block(self, blocks, start, field, delta, text, signature="") -> None:
        n = len(blocks)
        self.event(
            {"type": "content_block_start", "index": n, "content_block": start},
            "content_block_start",
        )
        name = {"input": "partial_json"}.get(field, field)
        for part in self.parts(text) if field else []:
            change = {"type": delta, name: part}
            self.event(
                {"type": "content_block_delta", "index": n, "delta": change}, "content_block_delta"
            )
        whole = dict(start)
        if field == "input":
            try:
                whole["input"] = json.loads(text)
            except ValueError:
                whole["input"] = {}
        elif field:
            whole[field] = text
        if signature:
            whole["signature"] = signature
            change = {"type": "signature_delta", "signature": signature}
            self.event(
                {"type": "content_block_delta", "index": n, "delta": change}, "content_block_delta"
            )
        self.event({"type": "content_block_stop", "index": n}, "content_block_stop")
        blocks.append(whole)


class _ChatReply(_Reply):
    def send(self, reply: list[tuple]) -> None:
        self.open()
        text, calls, finish = "", [], "stop"
        head = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": self.request.model}

        def delta(change: dict, reason: str | None = None) -> None:
            self.event(
                {**head, "choices": [{"index": 0, "delta": change, "finish_reason": reason}]}
            )

        delta({"role": "assistant", "content": ""})
        for piece in reply:
            kind = piece[0]
            if kind == "wait":
                time.sleep(piece[1])
            elif kind == "say":
                text += piece[1]
                for part in self.parts(piece[1]):
                    delta({"content": part})
            elif kind == "call":
                _, name, args, cid = piece
                raw = args if isinstance(args, str) else json.dumps(args)
                cid = cid or self.services._id("call")
                n, fn = len(calls), {"name": name, "arguments": ""}
                delta({"tool_calls": [{"index": n, "id": cid, "type": "function", "function": fn}]})
                for part in self.parts(raw):
                    delta({"tool_calls": [{"index": n, "function": {"arguments": part}}]})
                calls.append(
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}
                )
                finish = "tool_calls"
            elif kind == "refuse":
                text = piece[2] or "I'm sorry, I can't help with that."
                delta({"refusal": text})
                finish = "refused"
            elif kind == "stop":
                finish = piece[1]
            elif kind == "cut":
                self.drop()
                return
            elif kind == "fail_in_stream":
                self.event({"error": {"message": piece[2], "type": piece[1], "code": None}})
                self.close()
                return
        refused, finish = finish == "refused", "stop" if finish == "refused" else finish
        delta({}, finish)
        counts = self.services.usage
        usage = {
            "prompt_tokens": counts["input"] + counts["read"],
            "completion_tokens": counts["output"],
            "prompt_tokens_details": {"cached_tokens": counts["read"]},
        }
        if "cost" in counts:
            usage["cost"] = counts["cost"]  # OpenRouter, in dollars
        if (self.request.body.get("stream_options") or {}).get("include_usage"):
            self.event({**head, "choices": [], "usage": usage})
        self.event("[DONE]")
        self.close()
        if not self.streamed:
            message = {
                "role": "assistant",
                "content": None if refused else text,
                "refusal": text if refused else None,
            }
            message |= {"tool_calls": calls} if calls else {}
            choice = {"index": 0, "message": message, "finish_reason": finish}
            self.services._json(self.handler, 200, {**head, "choices": [choice], "usage": usage})


class _ResponsesReply(_Reply):
    def send(self, reply: list[tuple]) -> None:
        self.open()
        output: list[dict] = []
        reasons = self.request.effort not in ("", "none")
        summary = (self.request.body.get("reasoning") or {}).get("summary")
        response: dict = {"id": self.services._id("resp"), "object": "response", "status": "in_progress",
                          "model": self.request.model, "output": [], "error": None, "incomplete_details": None}  # fmt: skip
        self.typed("response.created", response=response)
        ending, status = "response.completed", "completed"
        for piece in reply:
            kind, n = piece[0], len(output)
            if kind == "wait":
                time.sleep(piece[1])
            elif kind == "think" and reasons:
                rid = self.services._id("rs")
                item: dict = {"id": rid, "type": "reasoning", "summary": []}
                self.typed("response.output_item.added", output_index=n, item=item)
                if summary:
                    where = {"item_id": rid, "output_index": n, "summary_index": 0}
                    part = {"type": "summary_text", "text": ""}
                    self.typed("response.reasoning_summary_part.added", **where, part=part)
                    for bit in self.parts(piece[1]):
                        self.typed("response.reasoning_summary_text.delta", **where, delta=bit)
                    item = {**item, "summary": [{"type": "summary_text", "text": piece[1]}]}
                self.finish(output, {**item, "encrypted_content": "sealed:" + rid})
            elif kind in ("say", "refuse"):
                mid, refused = self.services._id("msg"), kind == "refuse"
                text = (piece[2] or "I'm sorry, I can't help with that.") if refused else piece[1]
                item = {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                }
                self.typed("response.output_item.added", output_index=n, item=item)
                where = {"item_id": mid, "output_index": n, "content_index": 0}
                name = "response.refusal.delta" if refused else "response.output_text.delta"
                for bit in self.parts(text):
                    self.typed(name, **where, delta=bit)
                part = (
                    {"type": "refusal", "refusal": text}
                    if refused
                    else {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
                )
                more = reply[reply.index(piece) + 1 :]
                phase = "commentary" if any(p[0] == "call" for p in more) else "final_answer"
                self.finish(
                    output, {**item, "status": "completed", "content": [part], "phase": phase}
                )
            elif kind == "call":
                _, name, args, cid = piece
                raw = args if isinstance(args, str) else json.dumps(args)
                item = {"id": self.services._id("fc"), "type": "function_call", "status": "in_progress",
                        "call_id": cid or self.services._id("call"), "name": name, "arguments": ""}  # fmt: skip
                self.typed("response.output_item.added", output_index=n, item=item)
                where = {"item_id": item["id"], "output_index": n}
                for bit in self.parts(raw):
                    self.typed("response.function_call_arguments.delta", **where, delta=bit)
                self.typed("response.function_call_arguments.done", **where, arguments=raw)
                self.finish(output, {**item, "status": "completed", "arguments": raw})
            elif kind == "stop":
                ending, status = "response.incomplete", "incomplete"
                response["incomplete_details"] = {"reason": piece[1]}
            elif kind == "cut":
                self.drop()
                return
            elif kind == "fail_in_stream":
                response |= {"status": "failed", "error": {"code": piece[1], "message": piece[2]}}
                self.typed("response.failed", response=response)
                self.close()
                return
        counts = self.services.usage
        usage = {
            "input_tokens": counts["input"] + counts["read"] + counts["written"],
            "input_tokens_details": {
                "cached_tokens": counts["read"],
                "cache_write_tokens": counts["written"],
            },
            "output_tokens": counts["output"],
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        response |= {"status": status, "output": output, "usage": usage}
        self.typed(ending, response=response)
        self.close()
        if not self.streamed:
            self.services._json(self.handler, 200, response)

    def typed(self, name: str, **data: Any) -> None:
        self.event({"type": name, **data}, name)

    def finish(self, output: list[dict], item: dict) -> None:
        self.typed("response.output_item.done", output_index=len(output), item=item)
        output.append(item)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--script", help="a Python file with reply(body) -> list of pieces")
    ap.add_argument("--log", help="write each request here, one JSON object per line")
    args = ap.parse_args()
    services = CloudServices(args.port)
    if args.script:
        names: dict[str, Any] = dict(globals())
        with open(args.script, encoding="utf-8") as f:
            exec(compile(f.read(), args.script, "exec"), names)
        services.otherwise = names["reply"]
        names["services"] = services
    if args.log:
        answer = services._answer

        def logged(handler: Any) -> None:
            before = len(services.asked), len(services.refusals)
            answer(handler)
            line = {
                "path": handler.path,
                "body": services.asked[before[0]] if len(services.asked) > before[0] else None,
                "refused": services.refusals[before[1] :],
            }
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")

        services._answer = logged  # type: ignore[method-assign]
    print(f"READY {services.url}", flush=True)
    services._server.serve_forever()


if __name__ == "__main__":
    main()
