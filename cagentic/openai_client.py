"""OpenAI-compatible API client.

Works with OpenAI (api.openai.com), OpenRouter, Azure OpenAI, local OpenAI-
compatible servers (llama.cpp, vLLM, Ollama's /v1 endpoint), and any other
service that speaks the /chat/completions protocol.

Exposes the same interface as OllamaClient so the engine can use either
without modification.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Iterator
from urllib.parse import urlparse

import requests

from .ollama_client import OllamaError, _reason


class OpenAIError(OllamaError):
    """Raised on OpenAI / compatible-API errors."""


# "This model's maximum context length is 8192 tokens. However, your messages resulted in 9001
# tokens", and Anthropic's "prompt is too long: 208310 tokens > 200000 maximum".
_TOO_LONG_RX = (
    re.compile(r"maximum context length is (?P<limit>\d+) tokens\D+(?P<asked>\d+) tokens"),
    re.compile(r"prompt is too long: (?P<asked>\d+) tokens > (?P<limit>\d+)"),
)


def explain_refusal(service: str, status: int, body: str, model: str = "") -> tuple[str, bool]:
    """What a cloud service's error means, and whether asking again could help.

    The chat used to show the library's own words: "OpenAI streaming error: 401 Client Error:
    Unauthorized for url: https://api.openai.com/v1/chat/completions".
    """
    for rx in _TOO_LONG_RX:
        if m := rx.search(body):
            # In Ollama's wording, which is how the agent loop knows to shorten the chat and
            # try again (`engine._context_overflow`).
            return (
                f"request ({m['asked']} tokens) exceeds the available context size "
                f"({m['limit']} tokens)",
                False,
            )
    reason = _reason(body)
    if status == 401:
        return f"{service} refused the API key. Check it in Settings > Models.", False
    if status == 403:
        return f"{service} doesn't let this key use {model or 'this model'} ({reason}).", False
    if status == 404:
        name = f'"{model}"' if model else "this model"
        return f"{service} doesn't offer {name} to this key. Pick another model.", False
    if status == 402 or status in (400, 429) and re.search("quota|credit|billing", body):
        return (
            f"Your {service} account has no credit left. Add some on their website, or pick "
            "another model.",
            False,
        )
    if status == 429:
        return (
            f"{service} is limiting how much you can send right now. Wait a minute, then send "
            "your message again.",
            False,
        )
    if status >= 500:
        return f"{service} has a problem on its side ({reason}). Try again in a minute.", True
    return f"{service} refused the request: {reason}. Try again, or pick another model.", False


def explain_no_answer(service: str, exc: Exception, began: bool = False) -> tuple[str, bool]:
    """The same for a request that got no answer, or lost the connection during one."""
    if isinstance(exc, requests.Timeout) or "Read timed out" in str(exc):
        return f"{service} took too long to answer. Try again in a minute.", False
    if began:
        return (
            f"The connection to {service} was lost in the middle of the reply. Say "
            '"continue" to go on, or send your message again.',
            True,
        )
    if isinstance(exc, requests.exceptions.SSLError):
        return f"The secure connection to {service} failed. Check your network, then try again.", (
            False
        )
    from .providers import CLOUD, is_public

    if service not in [company for company, _ in CLOUD.values()] and not is_public(f"//{service}"):
        return (
            f"Nothing answers at {service}. Start the program that runs there, or change the "
            "address in Settings > Models.",
            False,
        )
    return f"Cagentic can't reach {service}. Check your internet connection and try again.", False


def read_usage(raw: Any) -> dict[str, int]:
    """Token counts out of an OpenAI-style `usage` object."""
    raw = raw if isinstance(raw, dict) else {}
    cached = int((raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "eval_count": int(raw.get("completion_tokens") or 0),
        # Cagentic counts the uncached rest as input; see providers.estimate_cost.
        "prompt_eval_count": max(0, int(raw.get("prompt_tokens") or 0) - cached),
        "cache_read_count": cached,
    }


_BUILTIN_MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
    "o1",
    "o1-mini",
    "o3-mini",
]


def _reasoning_in(message: dict) -> str:
    """Reasoning, for the servers that send it: DeepSeek, llama.cpp and older vLLM call the field
    `reasoning_content`, OpenRouter and newer vLLM `reasoning`. OpenAI itself sends none."""
    text = message.get("reasoning_content") or message.get("reasoning")
    return text if isinstance(text, str) else ""


def _make_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


class OpenAIClient:
    """HTTP wrapper around the OpenAI chat-completions API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 600.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )
        # Whether this service takes `stream_options`; a few refuse a field they don't know.
        self._usage_option = True

    @property
    def _service(self) -> str:
        """Who answers here, for a sentence a person reads."""
        where = urlparse(self.base_url)
        host = where.hostname or self.base_url
        if host.endswith("openai.com"):
            return "OpenAI"
        return f"{host}:{where.port}" if where.port else host

    def _send(self, body: dict, *, stream: bool = False) -> requests.Response:
        """Post a chat request; the response is a good one, or an OpenAIError says why not."""
        try:
            r = self._session.post(
                f"{self.base_url}/chat/completions",
                json=body,
                stream=stream,
                timeout=self.timeout,
            )
            if r.ok:
                return r
            with r:
                status, text = r.status_code, r.text[:2000]
        except requests.RequestException as e:
            words, retry = explain_no_answer(self._service, e)
            raise OpenAIError(words, retry=retry) from e
        if status in (400, 422) and "stream_options" in body and "stream_options" in text:
            self._usage_option = False
            return self._send({k: v for k, v in body.items() if k != "stream_options"}, stream=True)
        words, retry = explain_refusal(self._service, status, text, str(body.get("model") or ""))
        raise OpenAIError(words, retry=retry)

    # ------------------------------------------------------------------
    # Model listing
    # ------------------------------------------------------------------

    def list_models(self) -> list[str]:
        """Return available models, prefixed with 'openai:' for disambiguation."""
        try:
            r = self._session.get(
                f"{self.base_url}/models",
                timeout=10.0,
            )
            if r.ok:
                data = r.json().get("data") or []
                ids = sorted(m["id"] for m in data if isinstance(m, dict) and m.get("id"))
                if ids:
                    return [f"openai:{m}" for m in ids]
        except Exception:
            pass
        return [f"openai:{m}" for m in _BUILTIN_MODELS]

    # ------------------------------------------------------------------
    # Message normalisation
    # ------------------------------------------------------------------

    def _normalize(self, messages: list[dict]) -> list[dict]:
        """Rewrite Cagentic's internal message list for the OpenAI API.

        - Extract the system message and re-insert it at position 0.
        - Assign tool-call IDs to assistant tool_calls that lack them.
        - Match tool-result messages to preceding call IDs by tool name.
        - Merge back-to-back messages of the same role (OpenAI rejects them).
        """
        # ---- First pass: build the clean list --------------------------
        pending: dict[str, list[str]] = {}  # tool_name -> [call_id, ...]
        out: list[dict] = []

        for m in messages:
            role = m.get("role", "")

            if role == "system":
                out.append({"role": "system", "content": m.get("content") or ""})
                continue

            if role == "assistant":
                tcs = m.get("tool_calls") or []
                new_tcs = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    cid = tc.get("id") or _make_call_id()
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    args_str = json.dumps(args) if isinstance(args, dict) else str(args or "")
                    new_tcs.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
                    pending.setdefault(name, []).append(cid)
                if not new_tcs and not (m.get("content") or "").strip():
                    # Only reasoning so far, which has no field here. An empty
                    # assistant message is refused by some servers and tells the
                    # model it already answered.
                    continue
                out.append(
                    {
                        "role": "assistant",
                        "content": m.get("content") or "",
                        **({"tool_calls": new_tcs} if new_tcs else {}),
                    }
                )
                continue

            if role == "tool":
                name = m.get("name", "")
                queue = pending.get(name, [])
                if not queue:
                    # Orphan tool result — its originating assistant tool_call
                    # was dropped (e.g. during compaction). Fabricating a
                    # tool_call_id that references no assistant tool_call makes
                    # OpenAI reject the next request with HTTP 400, so drop the
                    # orphan result instead. (Matches the Anthropic client.)
                    continue
                cid = queue.pop(0)
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": str(m.get("content") or ""),
                    }
                )
                continue

            # user / other roles — OpenAI only accepts a known role, so coerce
            # anything unexpected (e.g. an empty/missing role) to "user".
            out.append({"role": role or "user", "content": m.get("content") or ""})

        # ---- Second pass: merge consecutive same-role messages ---------
        merged: list[dict] = []
        for m in out:
            if (
                merged
                and merged[-1]["role"] == m["role"]
                # Never merge "assistant" (carries tool_calls) or "tool"
                # (carries a distinct tool_call_id that must be preserved).
                and m["role"] not in ("assistant", "tool")
                and "tool_calls" not in merged[-1]
                and "tool_calls" not in m
            ):
                merged[-1]["content"] = (
                    str(merged[-1].get("content") or "") + "\n" + str(m.get("content") or "")
                ).strip()
            else:
                merged.append(m)

        return merged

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
        norm = self._normalize(messages)
        body: dict[str, Any] = {"model": model, "messages": norm}
        if tools:
            body["tools"] = tools
        if options and "temperature" in options:
            body["temperature"] = options["temperature"]

        try:
            data = self._send(body).json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise OpenAIError(self._not_a_service(), retry=False)

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tcs = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = args_raw  # not {}: the engine answers a call it can't read, unrun
            tcs.append(
                {
                    "id": tc.get("id"),
                    "function": {"name": fn.get("name", ""), "arguments": args},
                }
            )
        usage = read_usage(data.get("usage"))
        return {
            "role": msg.get("role", "assistant"),
            "content": msg.get("content") or "",
            "thinking": _reasoning_in(msg),
            "tool_calls": tcs,
            "usage": {
                "input": usage["prompt_eval_count"],
                "output": usage["eval_count"],
                "cache_read": usage["cache_read_count"],
            },
            **({"stop_reason": "length"} if choice.get("finish_reason") == "length" else {}),
        }

    def _not_a_service(self) -> str:
        return (
            f"What answered at {self.base_url} isn't an OpenAI-style service. Check the address in "
            "Settings > Models."
        )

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
        norm = self._normalize(messages)
        body: dict[str, Any] = {
            "model": model,
            "messages": norm,
            "stream": True,
        }
        if tools:
            body["tools"] = tools
        if options and "temperature" in options:
            body["temperature"] = options["temperature"]

        if self._usage_option:
            body["stream_options"] = {"include_usage": True}

        started = time.monotonic()
        full = thinking = ""
        tc_acc: list[dict] = []  # the calls so far, each still arriving in pieces
        by_index: dict[Any, dict] = {}
        usage: Any = None
        finish = ""
        understood = done = False

        # `with` guarantees the streaming response (and its socket) is closed
        # even when the consumer stops iterating early or the stream errors,
        # so connections return to the urllib3 pool rather than leaking.
        with self._send(body, stream=True) as r:
            try:
                for raw_line in r.iter_lines():
                    line = (
                        raw_line.decode("utf-8", "replace")
                        if isinstance(raw_line, bytes)
                        else raw_line
                    )
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        done = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    understood = True
                    # The status is spent once a reply has begun, so a failure arrives as a line
                    # of the stream. It was skipped, and the reply just stopped.
                    if chunk.get("error"):
                        raise self._stream_error(chunk["error"], model)
                    usage = chunk.get("usage") or usage
                    choice = (chunk.get("choices") or [{}])[0]
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    thought = _reasoning_in(delta)
                    if thought:
                        thinking += thought
                        yield ("thinking", thought)
                    text = delta.get("content") or ""
                    if text:
                        full += text
                        yield ("delta", text)

                    for tc_delta in delta.get("tool_calls") or []:
                        idx, cid = tc_delta.get("index", 0), tc_delta.get("id") or ""
                        call = by_index.get(idx)
                        # Some services number every call 0. A new id is a new call: added to the
                        # one before it, both had arguments that couldn't be read.
                        if call is None or (cid and call["id"] and cid != call["id"]):
                            call = {"id": "", "function": {"name": "", "arguments": ""}}
                            by_index[idx] = call
                            tc_acc.append(call)
                        call["id"] = cid or call["id"]
                        fn_d = tc_delta.get("function") or {}
                        call["function"]["name"] += fn_d.get("name") or ""
                        call["function"]["arguments"] += fn_d.get("arguments") or ""
            except requests.RequestException as e:
                words, retry = explain_no_answer(self._service, e, began=True)
                raise OpenAIError(words, retry=retry) from e
        if not understood and not done:
            raise OpenAIError(self._not_a_service(), retry=False)

        tcs = []
        for tc in tc_acc:
            args_str = tc["function"]["arguments"]
            try:
                args = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError:
                args = args_str  # not {}: the engine answers a call it can't read, unrun
            tcs.append(
                {
                    "id": tc.get("id") or _make_call_id(),
                    "function": {"name": tc["function"]["name"], "arguments": args},
                }
            )

        yield (
            "done",
            {
                "message": {
                    "role": "assistant",
                    "content": full,
                    "thinking": thinking,
                    "tool_calls": tcs,
                },
                **read_usage(usage),
                "total_duration_ns": int((time.monotonic() - started) * 1e9),
                "stop_reason": finish,
                **({} if finish or done else {"truncated": True}),
            },
        )

    def _stream_error(self, error: Any, model: str) -> OpenAIError:
        error = error if isinstance(error, dict) else {"message": str(error)}
        code = error.get("status") or error.get("code")
        # OpenAI names what went wrong during a reply instead of numbering it.
        named = {"insufficient_quota": 429, "rate_limit_exceeded": 429, "invalid_api_key": 401}
        status = code if isinstance(code, int) else named.get(str(code), 500)
        words, retry = explain_refusal(self._service, status, json.dumps(error), model)
        return OpenAIError(words, retry=retry)

    def unload(self, model: str) -> None:
        """No-op — cloud providers manage their own resources."""
