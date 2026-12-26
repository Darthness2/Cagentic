"""OpenAI-compatible API client.

Works with OpenAI (api.openai.com), OpenRouter, Azure OpenAI, local OpenAI-
compatible servers (llama.cpp, vLLM, Ollama's /v1 endpoint), and any other
service that speaks the /chat/completions protocol.

Exposes the same interface as OllamaClient so the engine can use either
without modification.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import time
import uuid
from datetime import date
from email.utils import parsedate_to_datetime
from typing import Any, Iterator, NamedTuple
from urllib.parse import urlparse

import requests

from .ollama_client import OllamaError, _error_text, _reason


class CloudError(OllamaError):
    """A service on the internet refused a request, or gave no answer."""

    # Seconds it asked to be left alone for, before the same request can work.
    wait = 0.0


class OpenAIError(CloudError):
    """Raised on OpenAI / compatible-API errors."""


# ---- what went wrong, in words a person can use ----------------------------------------------
#
# The status alone doesn't say it: an empty account is a 400 at Anthropic, a 402 at DeepSeek and a
# 429 at OpenAI, which also uses 429 for "wait a moment". The names and phrases below are from the
# services' own lists of errors (December 2026).

# A request that is too long, and by how much. In this order: OpenAI, DeepSeek, vLLM, OpenRouter
# and xAI; Anthropic; llama.cpp; LM Studio, twice; Mistral; Gemini; and an account whose limit per
# minute is smaller than this one request, which no waiting mends.
_TOO_LONG_RX = (
    r"maximum (?:context|prompt) length is (?P<limit>\d+)\D+(?P<asked>\d+)",
    r"prompt is too long: (?P<asked>\d+) tokens > (?P<limit>\d+)",
    r"request \((?P<asked>\d+) tokens\) exceeds the available context size \((?P<limit>\d+)",
    r"keep the first (?P<asked>\d+) tokens\D+context length of only (?P<limit>\d+)",
    r"n_keep\D+(?P<asked>\d+)\D+n_ctx\D+(?P<limit>\d+)",
    r"prompt contains (?P<asked>\d+) tokens.*?with (?P<limit>\d+) maximum context length",
    r"input token count \((?P<asked>\d+)\) exceeds the maximum\D+(?P<limit>\d+)",
    r"request too large.*?limit:? (?P<limit>\d+), requested:? (?P<asked>\d+)",
)
# The same without the numbers.
_TOO_LONG = (
    "context_length_exceeded",
    "exceed_context_size",
    "exceeds the context window",
    "exceeds the available context size",
    "greater than the context length",
    "exceed context limit",
)
_CHAT_TOO_LONG = "This chat is too long for"
_LATER = " Try again in a minute."
_NO_CREDIT = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_error",
    "billing_not_active",
    "credit balance is too low",
    "insufficient credits",
    "insufficient balance",
    "insufficient funds",
    "requires more credits",
    "exceeded your current quota",
    "check your billing",
)
_SPENT = ("spend_limit", "usage_limit_exceeded", "specified api usage limits", "billing_hard_limit")
_BUSY = ("overloaded", "slow_down", "at capacity")
_NOT_FROM_HERE = ("unsupported_country", "territory not supported", "location is not supported")

# In the middle of a stream there is only the name; the status was sent long before.
_STATUS_OF = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
}


class _Said(NamedTuple):
    """A service's error, out of whichever of the usual shapes it came in."""

    text: str = ""  # its own sentence
    names: str = ""  # its names for it: "invalid_request_error insufficient_quota"
    param: str = ""  # the field of the request it is about


def _read_error(body: str) -> _Said:
    try:
        data = json.loads(body)
    except ValueError:
        return _Said(_error_text(body))
    if isinstance(data, list) and data:
        data = data[0]  # Gemini sends a list with one error in it
    if not isinstance(data, dict):
        return _Said(_error_text(body))
    error = data.get("error")
    if not isinstance(error, dict):
        # {"detail": "Not Found"}, {"message": "..."}, {"error": "..."}
        error = {**data, "message": error or data.get("message") or data.get("detail") or ""}
    details, more = error.get("details"), error.get("metadata")
    if isinstance(more, dict) and isinstance(more.get("raw"), str) and more["raw"].strip():
        # OpenRouter writes "Provider returned error" and puts what the provider said beside it.
        inner = _read_error(more["raw"])
        if inner.text:
            return inner
    names = [error.get("type"), error.get("code"), error.get("status")]
    names += [details.get("error_code")] if isinstance(details, dict) else []
    message = error.get("message")
    return _Said(
        message if isinstance(message, str) else json.dumps(message),
        " ".join(name for name in names if isinstance(name, str)),
        str(error.get("param") or ""),
    )


def _how_long(seconds: float) -> str:
    """ "20 seconds", "3 minutes", "5 hours", for the middle of a sentence."""
    if seconds < 90:
        count, unit = max(1, math.ceil(seconds)), "second"
    elif seconds < 90 * 60:
        count, unit = math.ceil(seconds / 60), "minute"
    else:
        count, unit = math.ceil(seconds / 3600), "hour"
    return f"{count} {unit}{'' if count == 1 else 's'}"


_WAIT_RX = re.compile(r"(?:try again|retry) in ((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)[a-z]*\s*)+)", re.I)


def asked_to_wait(headers: Any, body: str = "") -> float:
    """How many seconds a service wants to be left alone for, or 0 when it doesn't say."""
    for name, unit in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = str((headers or {}).get(name) or "")
        with contextlib.suppress(ValueError):
            return max(0.0, float(value) * unit)
        with contextlib.suppress(ValueError, TypeError, IndexError):
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    if not (said := _WAIT_RX.search(body)):
        return 0.0
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", said[1].lower())
    return sum(float(n) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit] for n, unit in parts)


def explain_refusal(
    service: str, status: int, body: str, model: str = "", wait: float = 0.0
) -> tuple[str, bool]:
    """What a cloud service's error means, and whether asking again could help.

    The chat used to show the library's own words: "OpenAI streaming error: 401 Client Error:
    Unauthorized for url: https://api.openai.com/v1/chat/completions".
    """
    said = _read_error(body)
    about = f"{said.names} {said.text}".lower()

    def has(phrases: tuple[str, ...]) -> bool:
        return any(phrase in about for phrase in phrases)

    for rx in _TOO_LONG_RX:
        if m := re.search(rx, said.text, re.IGNORECASE | re.DOTALL):
            # In Ollama's wording, which is how the agent loop knows to shorten the chat and
            # try again (`engine._context_overflow`).
            return (
                f"request ({m['asked']} tokens) exceeds the available context size "
                f"({m['limit']} tokens)",
                False,
            )
    if has(_TOO_LONG):
        return f"{_CHAT_TOO_LONG} {model or 'this model'}. Start a new chat.", False
    reason, name = _reason(said.text), f'"{model}"' if model else "this model"
    if status == 401:
        return f"{service} refused the API key. Check it in Settings > Models.", False
    if has(_SPENT):
        until = ""
        if again := re.search(r"regain access on (\d{4}-\d\d-\d\d)", said.text):
            with contextlib.suppress(ValueError):
                day = date.fromisoformat(again[1])
                until = f", until {day.day} {day:%B %Y}"
        return (
            f"Your {service} account has reached its spending limit{until}. Raise the limit on "
            "their website, or pick another model.",
            False,
        )
    money = "quota" in about or "credit" in about or "billing" in about
    if status == 402 or (not wait and (has(_NO_CREDIT) or (status == 429 and money))):
        return (
            f"Your {service} account has no credit left. Add some on their website, or pick "
            "another model.",
            False,
        )
    if has(_NOT_FROM_HERE) or (
        # Anthropic's words for it, and the page of the guard in front of OpenAI.
        status == 403 and ("request not allowed" in about or body.lstrip().startswith("<"))
    ):
        return (
            f"{service} doesn't take requests from where you are, or not through your VPN. Pick "
            "another model.",
            False,
        )
    if status == 403 or "data retention" in about or "must be verified" in about:
        return (
            f"{service} doesn't let this key use {name} ({reason}). Pick another model.",
            False,
        )
    if status == 404 or "model_not_found" in about:
        return f"{service} doesn't offer {name} to this key. Pick another model.", False
    if status == 429 or "rate_limit" in about:
        return (
            f"{service} is limiting how much you can send right now. Wait "
            f"{_how_long(wait) if wait else 'a minute'}, then send your message again.",
            False,
        )
    if has(_BUSY):
        return f"{service} has too much to do right now.{_LATER}", True
    if status == 413:
        return (
            f"This is more than {service} takes at once. Send fewer or smaller pictures, or start "
            "a new chat.",
            False,
        )
    if status >= 500 or status == 408:
        return f"{service} has a problem on its side ({reason}).{_LATER}", True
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
    if service.partition(":")[0] in ("localhost", "127.0.0.1", "::1"):
        return (
            f"Nothing answers at {service}. Start the program that runs there, or change the "
            "address in Settings > Models.",
            False,
        )
    return f"Cagentic can't reach {service}. Check your internet connection and try again.", False


def refusal(
    kind: type[CloudError],
    service: str,
    status: int,
    body: str,
    model: str = "",
    headers: Any = None,
) -> CloudError:
    """The error to raise for an answer that isn't a good one."""
    wait = asked_to_wait(headers, _read_error(body).text)
    words, retry = explain_refusal(service, status, body, model, wait)
    told = {"true": True, "false": False}.get((headers or {}).get("x-should-retry") or "")
    error = kind(words, retry=retry if told is None else told)
    error.wait = wait
    if words.startswith(_CHAT_TOO_LONG):
        error.code = "too_long"
    return error


def refused_midway(
    kind: type[CloudError], service: str, error: Any, model: str, written: str
) -> CloudError:
    """The same for an error that arrives as a line of the stream, after *written*."""
    error = error if isinstance(error, dict) else {"message": str(error)}
    numbers = [error.get("status"), error.get("code")]
    named = [_STATUS_OF.get(str(error.get(key))) for key in ("type", "code")]
    status = next((n for n in [*numbers, *named] if isinstance(n, int)), 500)
    failed = refusal(kind, service, status, json.dumps({"error": error}), model)
    if written.strip():
        # Trying again throws away what is there already.
        failed.args = (str(failed).replace(_LATER, ' Say "continue" in a minute to go on.'),)
    return failed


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
                status, text, headers = r.status_code, r.text[:20_000], r.headers
        except requests.RequestException as e:
            words, retry = explain_no_answer(self._service, e)
            raise OpenAIError(words, retry=retry) from e
        if status in (400, 422) and "stream_options" in body and "stream_options" in text:
            self._usage_option = False
            return self._send({k: v for k, v in body.items() if k != "stream_options"}, stream=True)
        raise refusal(
            OpenAIError, self._service, status, text, str(body.get("model") or ""), headers
        )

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
                        raise refused_midway(
                            OpenAIError, self._service, chunk["error"], model, full
                        )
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

    def unload(self, model: str) -> None:
        """No-op — cloud providers manage their own resources."""
