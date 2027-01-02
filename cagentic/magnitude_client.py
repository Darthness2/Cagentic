"""Chat client for Magnitude, the second local engine beside Ollama.

Magnitude runs mixture-of-experts models larger than the graphics card by keeping the busy
experts there, the next ones in RAM and the rest on the SSD. It speaks the OpenAI chat protocol,
so this builds on `OpenAIClient`'s message rules and changes what differs for a local engine:

- nothing leaves the computer, so there is no key, and proxy settings are ignored;
- reasoning arrives in `reasoning_content` and is handed on apart from the answer, as
  `OllamaClient` does;
- the first message can spend minutes loading a 40 GB model, so the read timeout is long;
- errors are the engine's own sentence, not "400 Client Error" and a URL;
- when nothing answers, `ensure` gets one chance to start the engine before the chat fails;
- a picture goes along for a model that has eyes, which Magnitude says of each.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import requests

from .fmt import fmt_bytes
from .ollama_client import SHORT_THOUGHTS, OllamaError, OllamaUnreachableError
from .openai_client import OpenAIClient, OpenAIError, _make_call_id, read_usage
from .reasoning import answer_in, budget

_log = logging.getLogger(__name__)

PREFIX = "magnitude:"
# Magnitude never serves a model with less than this, except when a person forces it.
MIN_CONTEXT = 32768
NOT_RUNNING = (
    "Magnitude, which runs this model, didn't start. Try again in a minute, or pick another model."
)

_NO_WORDS = "Magnitude answered with an error ({}). Try again, or pick another model."

# How long a chat Magnitude serves each model with, by what it said last (`note_model`). It moves
# while the model is in use: with a limit on Magnitude's memory 128,000 became 32,768 (0.3.51), and
# a chat that went by the first number wasn't shortened until it was refused.
_contexts: dict[str, int] = {}
# The models that think before every answer. One of them refuses a request that wants its thoughts
# left out, instead of answering it with them: with thinking off in Settings that was every message,
# and always the one for the chat's name (LFM2.5, Dec 2026).
_always_think: set[str] = set()
# Whether each model can look at a picture.
_sees: dict[str, bool] = {}
# The efforts each model knows itself, by what Magnitude said of it. The others think as long as
# `reasoning.BUDGETS` lets them.
_efforts: dict[str, set[str]] = {}
EFFORTS = ("low", "medium", "high")
# The models whose Magnitude refused both, as an older version may.
_no_effort: set[str] = set()
_ABOUT_EFFORT = re.compile(r"reasoning|thinking|effort|budget", re.IGNORECASE)
_CANT_STOP_THINKING = re.compile(r"reasoning cannot be disabled", re.IGNORECASE)
# Those that were asked for a short answer without thoughts, and thought without a word about it.
_think_anyway: set[str] = set()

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


# What went wrong: the code that tells the page what to offer (`ollama_client.ERROR_CODES`), the
# codes Magnitude puts in its errors for it, and what to say. Its own words are for programs
# ("worker lost: the worker ended", with a page of its log behind it) or about its own app.
_PASSES = (
    "overloaded prices_pending model_busy model_not_ready memory_observation_unavailable "
    "gateway_unavailable"
)
_TROUBLE = (
    (
        "no_memory",
        "insufficient_memory memory_shortage",
        "This model ran out of memory{short}. Close other programs, or use a smaller model.",
    ),
    (
        "no_memory",
        "context_exceeds_memory",
        "This chat needs more memory than Magnitude can give this model. Start a new chat, or use "
        "a smaller model.",
    ),
    (
        "not_installed",
        "model_not_found model_not_installed",
        "{model} isn't installed. Download it under Models, or pick another one.",
    ),
    (
        "cant_run",
        "model_does_not_fit",
        "This model needs more memory than this computer has. Pick another model.",
    ),
    (
        "cant_run",
        "unsupported_model invalid_model_configuration model_context_too_small",
        "Magnitude can't run this kind of model yet. Pick another model.",
    ),
    (
        "cant_run",
        "integrity_failed invalid_model_package",
        "This model's file is damaged. Delete the model and download it again.",
    ),
    (
        "crashed",
        "worker_exited worker_unresponsive backend_error device_lost device_unavailable",
        "The model crashed in Magnitude. Try again, or pick another model.",
    ),
    (
        "other",
        "worker_spawn_failed model_load_failed model_transition_failed",
        "Magnitude couldn't load this model. Try again, or pick another model.",
    ),
    (
        "other",
        "model_unloaded model_instance_stopped",
        "The model was unloaded before it was done. Try again.",
    ),
    (
        "other",
        "weight_read_failed",
        "Magnitude couldn't read this model's files. Check the drive they are on, then try again.",
    ),
    (
        "other",
        _PASSES,
        "Magnitude is still getting ready. Try again in a moment.",
    ),
)


def explain(error: Any, model: str = "") -> tuple[str, str]:
    """One of Magnitude's `error` or `failure` objects, about *model*: what to tell the person, and
    its code in `ERROR_CODES`. ("", "other") for one this file has no words for."""
    error = error if isinstance(error, dict) else {}
    given = str(error.get("code") or "")
    for code, theirs, words in _TROUBLE:
        if given in theirs.split():
            room = error.get("shortage") if isinstance(error.get("shortage"), dict) else {}
            need, free = (int(room.get(k) or 0) for k in ("requiredBytes", "availableBytes"))
            short = f": it needs {fmt_bytes(need)} and {fmt_bytes(free)} is free" if need else ""
            named = f'"{PREFIX}{model}"' if model else "This model"
            return words.format(short=short, model=named), code
    return "", "other"


def known_context(model: str) -> int:
    """The longest chat *model* takes, in tokens. Magnitude itself says nothing about that while it
    isn't running, nor in its first minutes, so then it is what it was the last time."""
    if model not in _contexts:
        from . import magnitude  # not at the top, because it imports this file

        for m in magnitude.engine.known_models():
            note_model(m["id"], _contexts.get(m["id"]) or m.get("context"))
    return _contexts.get(model, MIN_CONTEXT)


def note_model(model: str, context: Any, always_thinks: bool = False) -> None:
    """Remember what Magnitude just said about *model*."""
    if isinstance(context, int) and context > 0:
        _contexts[model] = context
    if always_thinks:
        _always_think.add(model)


def _picture(encoded: str) -> dict:
    kinds = {"/9j/": "jpeg", "R0lG": "gif", "UklG": "webp"}
    address = f"data:image/{kinds.get(encoded[:4], 'png')};base64,{encoded}"
    return {"type": "image_url", "image_url": {"url": address}}


def _why_not() -> str:
    from . import magnitude  # not at the top, because it imports this file

    return magnitude.engine.trouble


def _lost(text: str) -> OpenAIError:
    """The exception for a request that broke off. Until the models are looked at again they are
    said to be as they were, and a message then waited for a crashed one without a word."""
    from . import magnitude  # not at the top, because it imports this file

    magnitude.engine.changed()
    # Asked again by itself, a model that crashed or was unloaded would be loaded once more, for
    # minutes and without a word.
    return OpenAIError(text, retry=False)


def _failed(error: Any, model: str = "", status: int = 0) -> OpenAIError:
    """The exception for the `error` object that a request to *model* was answered with."""
    text, code = explain(error, model)
    _log.warning("Magnitude answered %s to a request for %s: %s", status, model, str(error)[:1000])
    failure = _lost(text or _refused(error, model) or _NO_WORDS.format(status or "?"))
    failure.code = code
    failure.retry = isinstance(error, dict) and error.get("code") in _PASSES.split()
    return failure


def _refused(error: Any, model: str) -> str:
    """The engine's own sentence, for what isn't in the table."""
    if not isinstance(error, dict):
        return str(error or "")
    message = str(error.get("message") or "")
    if error.get("code") == "context_length_exceeded":
        # The agent loop shortens the conversation and tries again when it recognises this
        # refusal, which it does by Ollama's wording (`engine._context_overflow`).
        counts = re.findall(r"\d+", message)
        if len(counts) == 2:
            note_model(model, int(counts[1]))
            return (
                f"request ({counts[0]} tokens) exceeds the available context size "
                f"({counts[1]} tokens)"
            )
    return message


def _reason(response: requests.Response, model: str = "") -> OpenAIError:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        error = None
    return _failed(error, model, response.status_code)


class MagnitudeClient(OpenAIClient):
    passes_effort = True  # "effort" among the options of a request, see `_as_asked`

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
                raise _reason(r)
            data = r.json().get("data") or []
        except (requests.RequestException, ValueError, AttributeError) as exc:
            raise OllamaUnreachableError(NOT_RUNNING) from exc
        rows = [m for m in data if isinstance(m, dict) and m.get("id")]
        for m in rows:
            thoughts = m.get("reasoning")
            mandatory = isinstance(thoughts, dict) and thoughts.get("mandatory") is True
            if isinstance(thoughts, dict) and isinstance(thoughts.get("supported_efforts"), list):
                _efforts[m["id"]] = {e for e in thoughts["supported_efforts"] if isinstance(e, str)}
            note_model(m["id"], m.get("context_length"), mandatory)
            takes = (m.get("architecture") or {}).get("input_modalities")
            if isinstance(takes, list):
                _sees[m["id"]] = "image" in takes
        return rows

    def _learn(self) -> None:
        """Hear what Magnitude says about its models now. That takes it 5 ms."""
        with contextlib.suppress(OllamaError):
            self.models()

    def list_models(self) -> list[str]:
        return sorted(PREFIX + m["id"] for m in self.models())

    def model_limits(self, model: str) -> dict[str, Any]:
        """As `OllamaClient`'s: `vision`, absent while nobody has said (`QueryEngine.sees_pictures`)."""
        if model not in _sees:
            self._learn()
        if model not in _sees:  # not running yet, so what its list said the last time
            from . import magnitude  # not at the top, because it imports this file

            for m in magnitude.engine.known_models():
                if isinstance(m.get("vision"), bool):
                    _sees.setdefault(m["id"], m["vision"])
        return {"vision": _sees[model]} if model in _sees else {}

    # -- chat -----------------------------------------------------------------

    def _normalize(self, messages: list[dict]) -> list[dict]:
        """`OpenAIClient`'s, with the pictures, which it leaves out without a word."""
        if not any(m.get("images") for m in messages):
            return super()._normalize(messages)
        # It joins and drops messages, so every picture leaves a mark in its text and is put
        # back there. The mark is a new one each time: no text that a tool read can contain it.
        mark = uuid.uuid4().hex
        pictures: list[str] = []
        marked = []
        for m in messages:
            text = m.get("content") or ""
            for picture in m.get("images") or ():
                text = f"{text}<{mark}{len(pictures)}>"
                pictures.append(picture)
            marked.append({**m, "content": text})
        out: list[dict] = []
        shown: list[dict] = []  # by tools, whose answers can only be text
        for m in super()._normalize(marked):
            text, *rest = re.split(rf"<{mark}(\d+)>", str(m["content"]))
            parts = [_picture(pictures[int(n)]) for n in rest[::2]]
            text += "".join(rest[1::2])
            if m["role"] == "tool":
                shown += parts
            elif m["role"] != "user" and shown:
                out.append({"role": "user", "content": shown})
                shown = []
            elif shown or parts:
                words = [{"type": "text", "text": text}] if text.strip() else []
                out.append({**m, "content": [*words, *shown, *parts]})
                shown = []
                continue
            out.append({**m, "content": text})
        return [*out, {"role": "user", "content": shown}] if shown else out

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
        think = (options or {}).get("think", self.think)  # the options are for this one request
        if think is not None and (think or model not in _always_think):
            body["enable_thinking"] = think
        if think is not False and model not in _no_effort:
            self._as_asked(body, str((options or {}).get("effort")))
        return body

    @staticmethod
    def _as_asked(body: dict[str, Any], effort: str) -> None:
        """How much to think. Magnitude wasn't told, so Muse Glimmer thought at full strength
        whatever the dial said (Jan 2027)."""
        known = _efforts.get(body["model"])
        if known is None or effort not in EFFORTS:
            return
        if effort in known and len(known - {"none"}) > 1:
            body["reasoning_effort"] = effort
            body.pop("enable_thinking", None)  # it takes only one of the two
        elif known - {"none"}:
            body["thinking_budget_tokens"] = budget(effort, _contexts.get(body["model"], 0))

    def _post(self, body: dict, *, stream: bool) -> requests.Response:
        from . import magnitude

        with magnitude.engine.at_work():  # it may have to load the model first
            return self._send(body, stream=stream)

    def _send(self, body: dict, *, stream: bool) -> requests.Response:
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
                raise OllamaUnreachableError(_why_not()) from exc
            except requests.RequestException as exc:
                _log.warning("Magnitude didn't answer", exc_info=True)
                raise OpenAIError("Magnitude didn't answer. Try again.") from exc
            if r.ok:
                self._learn()  # each time, as its window can be another one than a message ago
                return r
            with r:
                why = _reason(r, body["model"])
            # Its engine has crashed and is being started again.
            if attempt == 1 and r.status_code in (502, 503) and self._ensure is not None:
                if self._ensure():
                    continue
            if body.get("enable_thinking") is False and _CANT_STOP_THINKING.search(str(why)):
                _always_think.add(body["model"])
                body = {k: v for k, v in body.items() if k != "enable_thinking"}
                return self._post(body, stream=stream)
            asked = {"reasoning_effort", "thinking_budget_tokens"} & body.keys()
            if asked and r.status_code in (400, 422) and _ABOUT_EFFORT.search(str(why)):
                _no_effort.add(body["model"])
                body = {k: v for k, v in body.items() if k not in asked}
                return self._post(body, stream=stream)
            raise why
        raise OllamaUnreachableError(NOT_RUNNING)

    def short_answer(self, model: str, prompt: str, limit: int = 32) -> str:
        """A few words for the app itself, such as a chat's name. Like `OllamaClient`'s."""
        if model not in _contexts:
            self._learn()
        thinks = model in _always_think or model in _think_anyway
        body = self._body(
            model,
            [{"role": "user", "content": prompt}],
            None,
            {"temperature": 0.2, "num_predict": limit + SHORT_THOUGHTS * thinks},
        )
        if model not in _always_think:
            body["enable_thinking"] = False  # or it reasons about a name first, limit and all
        try:
            choice = self._post(body, stream=False).json()["choices"][0]
            message = choice["message"]
            text, thoughts = message.get("content") or "", message.get("reasoning_content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return ""
        if text or not thoughts:
            return str(text)
        if choice.get("finish_reason") != "length":
            return answer_in(thoughts)
        if thinks:
            return ""
        _think_anyway.add(model)  # all it may write went into them
        return self.short_answer(model, prompt, limit)

    @staticmethod
    def _calls(raw: list[dict]) -> list[dict]:
        calls = []
        for tc in raw:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or "{}"
            # What can't be read stays as it came: the engine answers such a call without running it.
            with contextlib.suppress(json.JSONDecodeError):
                args = json.loads(args) if isinstance(args, str) else args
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
        usage = read_usage(data.get("usage"))
        return {
            "role": "assistant",
            "content": message.get("content") or "",
            "thinking": message.get("reasoning_content") or "",
            "tool_calls": self._calls(message.get("tool_calls") or []),
            "usage": {
                "input": usage["prompt_eval_count"],
                "output": usage["eval_count"],
                "cache_read": usage["cache_read_count"],
            },
        }

    def read_ahead(
        self, model: str, messages: list[dict], tools: list[dict] | None, options: dict | None
    ) -> None:
        """As `OllamaClient`'s, for a model that is in memory. Nothing begins with this: not
        Magnitude, if it was closed a moment ago, and no other load for a limit to the context."""
        body = self._body(model, messages, tools, {**(options or {}), "num_predict": 1})
        url = f"{self.base_url}/chat/completions"
        with self._session.post(
            url, json={**body, "stream": True}, stream=True, timeout=self._timeouts
        ) as r:
            for _ in r.iter_lines():
                pass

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
        full = thinking = ""
        finished = False
        calls: dict[int, dict] = {}
        usage: dict = {}
        from . import magnitude

        # At work until the last word, not only the first: an update of Magnitude waits for it.
        with magnitude.engine.at_work(), self._post(body, stream=True) as r:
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
                        raise _failed(chunk["error"], model)
                    usage = chunk.get("usage") or usage
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        thinking += delta["reasoning_content"]
                        yield ("thinking", delta["reasoning_content"])
                    if delta.get("content"):
                        full += delta["content"]
                        yield ("delta", delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        acc = calls.setdefault(
                            tc.get("index", 0),
                            {"id": "", "function": {"name": "", "arguments": ""}},
                        )
                        acc["id"] = tc.get("id") or acc["id"]
                        fn = tc.get("function") or {}
                        acc["function"]["name"] += fn.get("name") or ""
                        part = fn.get("arguments") or ""
                        acc["function"]["arguments"] += part
                        yield ("call", (tc.get("index", 0), acc["function"]["name"], part))
                    finished = finished or bool(choice.get("finish_reason"))
            except requests.RequestException as exc:
                raise _lost("Magnitude stopped in the middle of the reply. Try again.") from exc
        yield (
            "done",
            {
                "message": {
                    "role": "assistant",
                    "content": full,
                    "thinking": thinking,
                    # Half a call from a cut stream must not run with arguments it guessed.
                    "tool_calls": self._calls([calls[i] for i in sorted(calls)])
                    if finished
                    else [],
                },
                **read_usage(usage),
                "total_duration_ns": int((time.monotonic() - started) * 1e9),
                **({} if finished else {"truncated": True}),
            },
        )
