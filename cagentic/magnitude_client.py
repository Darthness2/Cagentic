"""Chat client for Magnitude, the second local engine beside Ollama.

Magnitude runs mixture-of-experts models larger than the graphics card by keeping the busy
experts there, the next ones in RAM and the rest on the SSD. It speaks the OpenAI chat protocol,
so this builds on `OpenAIClient`'s message rules and changes what differs for a local engine:

- nothing leaves the computer, so there is no key, and proxy settings are ignored;
- reasoning arrives in `reasoning_content` and is wrapped in <think> tags, the one shape every
  front end already draws (`OllamaClient` does the same);
- the first message can spend minutes loading a 40 GB model, so the read timeout is long;
- errors are the engine's own sentence, not "400 Client Error" and a URL;
- when nothing answers, `ensure` gets one chance to start the engine before the chat fails.

Images in a conversation are not sent yet: `OpenAIClient._normalize` has no form for them.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

import requests

from .ollama_client import OllamaError, OllamaUnreachableError
from .openai_client import OpenAIClient, OpenAIError, _make_call_id

PREFIX = "magnitude:"
# Magnitude never serves a model with less than this, except when a person forces it.
MIN_CONTEXT = 32768
NOT_RUNNING = (
    "Magnitude, which runs this model, didn't start. Try again in a minute, or pick another model."
)

# What Magnitude said it serves each model with. `providers.context_window_for` has no client to
# ask and is called on every step of a turn, so the last answer is remembered here.
_contexts: dict[str, int] = {}

# Cagentic's dial names (Ollama's) and Magnitude's. The rest of the dials have no equivalent.
_OPTIONS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "repeat_penalty": "repetition_penalty",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "seed": "seed",
}


def known_context(model: str) -> int:
    return _contexts.get(model, MIN_CONTEXT)


def forget_context(model: str) -> None:
    """Its window was changed, so the next message asks again."""
    _contexts.pop(model, None)


def _explain(error: Any) -> str:
    """The engine's own sentence out of its `error` object."""
    if not isinstance(error, dict):
        return str(error or "")
    message = str(error.get("message") or "")
    if error.get("code") == "context_length_exceeded":
        # The agent loop shortens the conversation and tries again when it recognises this
        # refusal, which it does by Ollama's wording (`engine._context_overflow`).
        counts = re.findall(r"\d+", message)
        if len(counts) == 2:
            return (
                f"request ({counts[0]} tokens) exceeds the available context size "
                f"({counts[1]} tokens)"
            )
    return message


def _reason(response: requests.Response) -> str:
    try:
        message = _explain(response.json().get("error"))
    except (ValueError, AttributeError):
        message = ""
    return message or f"Magnitude answered with an error ({response.status_code})."


class MagnitudeClient(OpenAIClient):
    def __init__(
        self,
        base_url: str,
        *,
        read_timeout: float = 1800.0,
        num_predict: int = -1,
        think: bool | None = None,
        ensure: Callable[[], bool] | None = None,
        prepare: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(api_key="local", base_url=base_url.rstrip("/") + "/inference/v1")
        self._session.trust_env = False
        self._timeouts = (5.0, read_timeout)
        self.num_predict = num_predict
        self.think = think
        self._ensure = ensure
        self._prepare = prepare

    # -- models ---------------------------------------------------------------

    def models(self) -> list[dict]:
        """The models Magnitude can answer with now. Never starts the engine."""
        try:
            r = self._session.get(f"{self.base_url}/models", timeout=(2.0, 10.0))
            if not r.ok:
                raise OpenAIError(_reason(r))
            data = r.json().get("data") or []
        except (requests.RequestException, ValueError, AttributeError) as exc:
            raise OllamaUnreachableError(NOT_RUNNING) from exc
        rows = [m for m in data if isinstance(m, dict) and m.get("id")]
        for m in rows:
            if isinstance(m.get("context_length"), int) and m["context_length"] > 0:
                _contexts[m["id"]] = m["context_length"]
        return rows

    def list_models(self) -> list[str]:
        return sorted(PREFIX + m["id"] for m in self.models())

    # -- chat -----------------------------------------------------------------

    def _body(
        self, model: str, messages: list[dict], tools: list[dict] | None, options: dict | None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": self._normalize(messages)}
        if tools:
            body["tools"] = tools
        for ours, theirs in _OPTIONS.items():
            if (options or {}).get(ours) is not None:
                body[theirs] = (options or {})[ours]
        limit = (options or {}).get("num_predict", self.num_predict)
        if isinstance(limit, int) and limit > 0:
            body["max_tokens"] = limit
        if self.think is not None:
            body["enable_thinking"] = self.think
        return body

    def _post(self, body: dict, *, stream: bool) -> requests.Response:
        url = f"{self.base_url}/chat/completions"
        for attempt in (1, 2):
            if self._prepare is not None:
                self._prepare(body["model"])  # each time: the engine may only be up since "ensure"
            try:
                r = self._session.post(url, json=body, stream=stream, timeout=self._timeouts)
            except requests.ConnectionError as exc:
                # A refused connection means nothing was generated, so sending it again is safe.
                if attempt == 1 and self._ensure is not None and self._ensure():
                    continue
                raise OllamaUnreachableError(NOT_RUNNING) from exc
            except requests.RequestException as exc:
                raise OpenAIError(f"Magnitude didn't answer: {exc}") from exc
            if r.ok:
                if body["model"] not in _contexts:
                    # The engine may have started just now, so nothing has listed it yet.
                    with contextlib.suppress(OllamaError):
                        self.models()
                return r
            with r:
                raise OpenAIError(_reason(r))
        raise OllamaUnreachableError(NOT_RUNNING)

    def short_answer(self, model: str, prompt: str, limit: int = 32) -> str:
        """A few words for the app itself, such as a chat's name. Like `OllamaClient`'s."""
        body = self._body(
            model,
            [{"role": "user", "content": prompt}],
            None,
            {"temperature": 0.2, "num_predict": limit},
        )
        body["enable_thinking"] = False  # or it reasons about a name first, limit and all
        try:
            message = self._post(body, stream=False).json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            return ""
        return str(message.get("content") or "")

    @staticmethod
    def _calls(raw: list[dict]) -> list[dict]:
        calls = []
        for tc in raw:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {}
            calls.append(
                {
                    "id": tc.get("id") or _make_call_id(),
                    "function": {"name": fn.get("name") or "", "arguments": args},
                }
            )
        return calls

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
    ) -> dict:
        r = self._post(self._body(model, messages, tools, options), stream=False)
        try:
            data = r.json()
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise OpenAIError("Magnitude sent an answer that couldn't be read.") from exc
        content = message.get("content") or ""
        if message.get("reasoning_content"):
            content = f"<think>{message['reasoning_content']}</think>{content}"
        usage = _usage(data.get("usage"))
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": self._calls(message.get("tool_calls") or []),
            "usage": {
                "input": usage["prompt_eval_count"],
                "output": usage["eval_count"],
                "cache_read": usage["cache_read_count"],
            },
        }

    def chat_stream_assembled(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
    ) -> Iterator[tuple[str, Any]]:
        body = self._body(model, messages, tools, options)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        started = time.monotonic()
        full = ""
        thinking = finished = False
        calls: dict[int, dict] = {}
        usage: dict = {}
        with self._post(body, stream=True) as r:
            try:
                for raw in r.iter_lines():
                    line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        finished = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    # Once a reply has begun, the status is spent: a failure is an event.
                    if chunk.get("error"):
                        raise OpenAIError(_explain(chunk["error"]) or "Magnitude failed.")
                    usage = chunk.get("usage") or usage
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    piece = ""
                    if delta.get("reasoning_content"):
                        piece = ("" if thinking else "<think>") + delta["reasoning_content"]
                        thinking = True
                    if delta.get("content"):
                        piece += ("</think>" if thinking else "") + delta["content"]
                        thinking = False
                    if piece:
                        full += piece
                        yield ("delta", piece)
                    for tc in delta.get("tool_calls") or []:
                        acc = calls.setdefault(
                            tc.get("index", 0),
                            {"id": "", "function": {"name": "", "arguments": ""}},
                        )
                        acc["id"] = tc.get("id") or acc["id"]
                        fn = tc.get("function") or {}
                        acc["function"]["name"] += fn.get("name") or ""
                        acc["function"]["arguments"] += fn.get("arguments") or ""
                    finished = finished or bool(choice.get("finish_reason"))
            except requests.RequestException as exc:
                raise OpenAIError("Magnitude stopped in the middle of the reply.") from exc
        if thinking:
            full += "</think>"
            yield ("delta", "</think>")
        yield (
            "done",
            {
                "message": {
                    "role": "assistant",
                    "content": full,
                    # Half a call from a cut stream must not run with arguments it guessed.
                    "tool_calls": self._calls([calls[i] for i in sorted(calls)])
                    if finished
                    else [],
                },
                **_usage(usage),
                "total_duration_ns": int((time.monotonic() - started) * 1e9),
                **({} if finished else {"truncated": True}),
            },
        )


def _usage(raw: Any) -> dict[str, int]:
    raw = raw if isinstance(raw, dict) else {}
    cached = int((raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "eval_count": int(raw.get("completion_tokens") or 0),
        # Cagentic counts the uncached rest as input; see providers.estimate_cost.
        "prompt_eval_count": max(0, int(raw.get("prompt_tokens") or 0) - cached),
        "cache_read_count": cached,
    }
