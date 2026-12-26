"""OpenAI-compatible API client.

Works with OpenAI (api.openai.com, by its /responses protocol), OpenRouter, Azure
OpenAI, local OpenAI-compatible servers (llama.cpp, vLLM, Ollama's /v1 endpoint),
and any other service that speaks the /chat/completions protocol.

Exposes the same interface as OllamaClient so the engine can use either
without modification.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import re
import threading
import time
import uuid
from datetime import date
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Generator, Iterable, Iterator, NamedTuple
from urllib.parse import urlparse

import requests

from . import hang_up
from .ollama_client import OllamaError, _error_text, _reason

# How long to wait before asking a service again, each time that didn't help. All of them while
# it takes no more for the moment, or where a job in the middle would be lost. Otherwise the first
# two: who has just sent a message would rather know.
_PAUSES = (2, 5, 10, 20, 40)
# A limit for a day is not waited out, one for a minute is.
_LONGEST_WAIT = 120


class CloudError(OllamaError):
    """A service on the internet refused a request, or gave no answer."""

    # Seconds it asked to be left alone for, before the same request can work.
    wait = 0.0
    # It takes no more for the moment, from this account or from anybody.
    busy = False
    # The service's own safety check stopped it, and would stop every request that holds it.
    declined = False

    def pause(self, tried: int, patient: bool = False) -> float | None:
        """Seconds to wait before asking again, which was done *tried* times. None to give up."""
        pauses = _PAUSES if self.busy or patient else _PAUSES[:2]
        if not self.retry or tried >= len(pauses) or self.wait > _LONGEST_WAIT:
            return None
        return max(self.wait, pauses[tried])

    @property
    def _what(self) -> str:
        """What happened, without the advice at the end on when to try again."""
        text = re.sub(r", then try again\.$", ".", str(self))
        return re.sub(r" (?:Try again|Wait|Say)\b[^.]*\.$", "", text)

    def in_the_meantime(self, seconds: float) -> str:
        return f"{self._what} Trying again in {_how_long(seconds)}."

    def after_some_steps(self) -> str:
        """For a turn that has done something already: sending the message again starts over."""
        when = _how_long(self.wait) if self.wait else "a minute"
        return f'{self._what} Say "continue" in {when} to go on.' if self.retry else str(self)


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
# OpenAI's names for it, Azure's, and the words of those that have no name for it.
_DECLINED_RX = re.compile(
    r"\b(?:cyber|bio|misalignment|content)_policy|content_filter|content management policy"
    r"|(?:prompt|input) was flagged"
)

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


def read_error(body: str) -> _Said:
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
        inner = read_error(more["raw"])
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
) -> tuple[str, str]:
    """What a cloud service's error means, and which kind it is: "busy" and "again" can go better
    later, "too_long" with a shorter chat, "declined" with other words, and the rest not at all.

    The chat used to show the library's own words: "OpenAI streaming error: 401 Client Error:
    Unauthorized for url: https://api.openai.com/v1/chat/completions".
    """
    said = read_error(body)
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
                "too_long",
            )
    if has(_TOO_LONG):
        return f"This chat is too long for {model or 'this model'}. Start a new chat.", "too_long"
    if _DECLINED_RX.search(about):
        return str(declined(CloudError, service, said.text)), "declined"
    reason, name = _reason(said.text), f'"{model}"' if model else "this model"
    if status == 401:
        return f"{service} refused the API key. Check it in Settings > Models.", ""
    if has(_SPENT):
        until = ""
        if again := re.search(r"regain access on (\d{4}-\d\d-\d\d)", said.text):
            with contextlib.suppress(ValueError):
                day = date.fromisoformat(again[1])
                until = f", until {day.day} {day:%B %Y}"
        return (
            f"Your {service} account has reached its spending limit{until}. Raise the limit on "
            "their website, or pick another model.",
            "",
        )
    money = "quota" in about or "credit" in about or "billing" in about
    if status == 402 or (not wait and (has(_NO_CREDIT) or (status == 429 and money))):
        return (
            f"Your {service} account has no credit left. Add some on their website, or pick "
            "another model.",
            "",
        )
    if has(_NOT_FROM_HERE) or (
        # Anthropic's words for it, and the page of the guard in front of OpenAI.
        status == 403 and ("request not allowed" in about or body.lstrip().startswith("<"))
    ):
        return (
            f"{service} doesn't take requests from where you are, or not through your VPN. Pick "
            "another model.",
            "",
        )
    if status == 403 or "data retention" in about or "must be verified" in about:
        return (
            f"{service} doesn't let this key use {name} ({reason}). Pick another model.",
            "",
        )
    if status == 404 or "model_not_found" in about:
        return f"{service} doesn't offer {name} to this key. Pick another model.", ""
    if status == 429 or "rate_limit" in about:
        return (
            f"{service} is limiting how much you can send right now. Wait "
            f"{_how_long(wait) if wait else 'a minute'}, then send your message again.",
            "busy",
        )
    if has(_BUSY):
        return f"{service} has too much to do right now.{_LATER}", "busy"
    if status == 413:
        return (
            f"This is more than {service} takes at once. Send fewer or smaller pictures, or start "
            "a new chat.",
            "",
        )
    if status >= 500 or status == 408:
        return f"{service} has a problem on its side ({reason}).{_LATER}", "again"
    return f"{service} refused the request: {reason}. Try again, or pick another model.", ""


def patience(seconds: float) -> tuple[float, float]:
    """How long to wait for a connection, and then for each piece of an answer. With one number for
    both, a network that swallows what it doesn't let through kept a message waiting for minutes."""
    return min(15.0, seconds), seconds


def explain_no_answer(
    service: str, exc: Exception, base: str = "", began: bool = False
) -> tuple[str, bool]:
    """The same for a request that got no answer from *service*, or lost the connection during
    one, and whether to ask again. *base* is the address, where the person chose it."""
    from .providers import is_public

    if isinstance(exc, (UnicodeError, requests.exceptions.InvalidHeader)):
        # The key: "sk-…abcd", say, as a website lists it. No request can hold that.
        return explain_refusal(service, 401, "")[0], False
    if isinstance(exc, (requests.exceptions.ProxyError, requests.exceptions.InvalidProxyURL)):
        return (
            f"The proxy that this computer goes online through didn't let Cagentic reach {service}. "
            "Check the proxy in this computer's network settings, or your VPN, then try again.",
            False,
        )
    if isinstance(exc, ValueError):
        return (
            f'"{service}" isn\'t an address that can be asked. It has to start with http:// or '
            "https://. Change the address in Settings > Models.",
            False,
        )
    about = str(exc).lower()
    nearby = bool(base) and not is_public(base)
    later = _LATER if nearby else " Try again in a minute, or use another network."
    if isinstance(exc, requests.ConnectTimeout):
        if not nearby:
            return f"{service} doesn't answer. It may be down, or your network blocks it.{later}", (
                False
            )
    elif isinstance(exc, requests.Timeout) or "read timed out" in about:
        return f"{service} took too long to answer.{_LATER}", False
    if began:
        return (
            f"The connection to {service} was lost in the middle of the reply. Say "
            '"continue" to go on, or send your message again.',
            True,
        )
    # It was there and ended: "eof" while it was being secured, the others later.
    if re.search(r"connection (?:aborted|broken)|ended prematurely|\beof\b", about):
        return f"The connection to {service} was lost before it answered.{later}", True
    if isinstance(exc, requests.exceptions.SSLError):
        return _not_secure(service, about, base), False
    if nearby:
        return (
            f"Nothing answers at {service}. Start the program that runs there, or change the "
            "address in Settings > Models.",
            False,
        )
    return f"Cagentic can't reach {service}. Check your internet connection, then try again.", True


def _not_secure(service: str, about: str, base: str) -> str:
    """Why there is no secure connection. Nothing was sent then, the key least of all."""
    today = f"{date.today().day} {date.today():%B %Y}"
    if "not yet valid" in about or "has expired" in about:
        if base:
            return (
                f"The certificate of {service} isn't valid on {today}, the date of this "
                "computer's clock. Set the clock if that is wrong. If it is right, the "
                "certificate has to be renewed."
            )
        return (
            f"This computer's clock says {today}, and on that date there is no safe connection to "
            f"{service}. Set the date and time of this computer, then try again."
        )
    if not base:
        return (
            f"Something stands between this computer and {service}, so nothing was sent. It can be "
            "a Wi-Fi where you have to sign in first, an antivirus program, or the network of a "
            "school or an office. Open a page in your browser to see, or use another network."
        )
    if "certificate" not in about:  # "wrong version number", "record layer failure"
        return (
            f"{service} takes no secure connection. If it is a program of your own that runs "
            "there, use http:// and not https:// for its address in Settings > Models."
        )
    return (
        f"This computer doesn't trust the certificate of {service}, so nothing was sent. Install "
        "it on this computer, or use an address that has a certificate everybody trusts."
    )


def refusal(
    kind: type[CloudError],
    service: str,
    status: int,
    body: str,
    model: str = "",
    headers: Any = None,
) -> CloudError:
    """The error to raise for an answer that isn't a good one."""
    wait = asked_to_wait(headers, read_error(body).text)
    words, what = explain_refusal(service, status, body, model, wait)
    told = str((headers or {}).get("x-should-retry") or "").lower()
    error = kind(words, retry=told != "false" if what in ("busy", "again") else told == "true")
    error.wait, error.busy, error.declined = wait, what == "busy", what == "declined"
    if what == "too_long":
        error.code = what
    return error


def declined(kind: type[CloudError], service: str, why: str = "") -> CloudError:
    """The error for a reply that the service's safety check stopped: before it began, or in the
    middle, when what is there so far may be half a sentence or a tool call that must not run."""
    said = f': "{_reason(why)}."' if why.strip() else "."
    error = kind(
        f"{service}'s safety check stopped this reply{said} Reword your message, or go on with "
        "something else: what was stopped isn't sent again. Pick another model.",
        retry=False,
    )
    error.declined = True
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
        failed.args = (failed.after_some_steps(),)
    return failed


def read_usage(raw: Any) -> dict[str, int]:
    """Token counts out of a `usage` object: /chat/completions names them after the prompt and the
    completion, /responses after input and output."""
    raw = raw if isinstance(raw, dict) else {}
    details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    written = int(details.get("cache_write_tokens") or 0)
    asked = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
    return {
        "eval_count": int(raw.get("completion_tokens") or raw.get("output_tokens") or 0),
        # Cagentic counts the uncached rest as input; see providers.estimate_cost.
        "prompt_eval_count": max(0, asked - cached - written),
        "cache_read_count": cached,
        "cache_write_count": written,
    }


def read_events(response: requests.Response) -> Iterator[dict]:
    """The JSON of every event in a stream. The "[DONE]" that ends some comes as an empty one."""
    for raw in response.iter_lines():
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue  # the event's name, which its data repeats, or a sign of life
        payload = line[5:].strip()
        if payload == "[DONE]":
            yield {}
            return
        with contextlib.suppress(json.JSONDecodeError):
            event = json.loads(payload)
            if isinstance(event, dict):
                yield event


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


_NO_RESULT = "ERROR: this step was interrupted, so there is no result."


def tidy_history(
    messages: list[dict], strict: bool, unseen: Callable[[str], str] = lambda _picture: ""
) -> list[dict]:
    """The chat with every call named, numbered and answered once, whoever wrote it.

    The services refuse a request over a single call without a result, a name with a dot in it or
    an id they have seen before, and with it every later message of that chat. A chat can hold all
    of that: another model wrote it, or the app was closed in the middle of a step. With *strict*
    an id is also made to fit; some services' models read their own odd ones, so those stay there.

    *unseen* says why the model can't be sent a picture, or "" when it can: see `Eyes`.
    """
    out: list[dict] = []
    waiting: list[dict] = []  # the results that the last step still needs, one per call
    seen: set[str] = set()
    for m in messages:
        role, content = m.get("role") or "user", m.get("content") or ""
        if pictures := m.get("images"):
            m = {**m, "images": [p for p in pictures if not unseen(p)]}
            content = "\n\n".join(dict.fromkeys(filter(None, [content, *map(unseen, pictures)])))
        if role == "tool":
            named = (i for i, call in enumerate(waiting) if call["name"] == _call_name(m))
            if waiting:
                out.append({**m, **waiting.pop(next(named, 0)), "content": str(content)})
            continue  # without a call it has nothing to belong to: that was left out earlier
        out += [{**call, "content": _NO_RESULT} for call in waiting]
        waiting = []
        calls = []
        for tc in (role == "assistant" and m.get("tool_calls")) or []:
            fn = tc.get("function") or {}
            name, cid = _call_name(fn), str(tc.get("id") or "")
            if not cid or (
                strict and (cid in seen or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cid))
            ):
                # Counted, not drawn: a request that begins like the last one is read from the
                # service's cache, at a tenth of the price.
                cid = next(i for n in itertools.count(len(seen)) if (i := f"call_{n}") not in seen)
            seen.add(cid)
            calls.append({"id": cid, "function": {"name": name, "arguments": _call_input(fn)}})
            waiting.append({"role": "tool", "name": name, "tool_call_id": cid})
        if calls or str(content).strip() or m.get("images"):
            # A reply that only holds reasoning has nothing to send, and an empty message is
            # refused by some and tells others that the model has already answered.
            out.append({**m, "role": role, "content": content, "tool_calls": calls})
    return out + [{**call, "content": _NO_RESULT} for call in waiting]


def _call_name(function: dict) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(function.get("name") or ""))[:64] or "unknown"


def _call_input(function: dict) -> dict:
    args = function.get("arguments")
    with contextlib.suppress(ValueError):
        # NaN and Infinity, which a model can write, are not JSON to anybody but Python.
        args = json.dumps(args) if not isinstance(args, str) else args
        args = json.loads(args, parse_constant=lambda _name: None)
    return args if isinstance(args, dict) else {}


# A picture is known by its first bytes. Its name can be wrong, and a service refuses a picture
# that isn't what it is said to be.
_PICTURES = {"/9j/": "jpeg", "iVBORw0KGgo": "png", "R0lGOD": "gif", "UklGR": "webp"}
_ABOUT_PICTURES = re.compile(
    r"(?<![a-z])image|\bvision\b|multi-?modal|content\W.{0,60}must be a string|expected `text`",
    re.I,
)
# Of those, the ones about this picture. The others say that the model can't see any.
_THIS_PICTURE = re.compile(
    r"(valid|unsupported|process|load|decode|read) (\w+ )?image|image data|image\.source|base64"
    r"|dimension|exceed|too (large|small)|appears to be",
    re.I,
)
# What the model reads in place of a picture. Without it, it describes one it never saw.
_NO_EYES = "(There is a picture here, and you can't see pictures. Say that.)"
_NOT_SENT = (
    "(There is a picture here that couldn't be sent to you. It is damaged, too large, or not a "
    "PNG, JPEG, GIF or WebP. Say that.)"
)


def picture_type(encoded: str) -> str:
    """ "image/png" and the like, or "" for a kind that the services don't take."""
    return next(
        (f"image/{kind}" for start, kind in _PICTURES.items() if encoded.startswith(start)), ""
    )


class Eyes:
    """Which pictures a model can be sent, learned from what is refused.

    Pictures were left out of every request without a word, and the model described one it had
    never got. One that is refused is left out as well, but the model is told so: it stays in the
    chat, and would have every later message refused.
    """

    def __init__(self, most: int) -> None:
        self._most = most  # the longest that a picture may be, in base64
        self._blind: set[str] = set()
        self._bad: set[int] = set()

    def unseen(self, model: str, picture: str) -> str:
        if model in self._blind:
            return _NO_EYES
        fits = picture_type(picture) and len(picture) <= self._most
        return "" if fits and hash(picture) not in self._bad else _NOT_SENT

    def refused(self, model: str, said: _Said, messages: list[dict], bad: list[str]) -> bool:
        """Whether to ask again, now that this is known. Without a hint which picture is *bad* it
        is taken to be the newest: the ones before it went through."""
        if not _ABOUT_PICTURES.search(f"{said.names} {said.text}"):
            return False
        sent = [[p for p in m.get("images") or () if not self.unseen(model, p)] for m in messages]
        newest: list[str] = next(filter(None, reversed(sent)), [])
        if not newest:
            self._blind.discard(model)  # it wasn't about the pictures after all
        elif "image" in said.names or _THIS_PICTURE.search(said.text):
            self._bad.update(map(hash, bad or newest))
        else:
            self._blind.add(model)
        return bool(newest)

    def limits(self, model: str) -> dict:
        return {"vision": False} if model in self._blind else {}


def as_bytes(body: dict) -> bytes:
    """A request as it goes out. Half a character (a cut emoji, a broken file name) would make all
    of it unreadable to the service."""
    return json.dumps(body, ensure_ascii=False).encode("utf-8", "replace")


# OpenAI's own models that don't reason, the only ones that take a `temperature`. The newer ones
# refuse the whole request over it, so a name that isn't known here gets none.
_NOT_REASONING = ("gpt-3", "gpt-4", "chatgpt-4")

# What a request can do without, and how a refusal names it when it doesn't say `param`.
_SPARE = {
    "stream_options": r"stream_options",
    "temperature": r"temperature",
    "reasoning.summary": r"reasoning[. ]summar",
    "reasoning.effort": r"reasoning\.effort",
    "reasoning": r"['\"`]reasoning['\"`]",
    "stream": r"verified to stream",
}
# The parts of a reply that go back to the service in the next request, and nothing else of it:
# it refuses some of what it sends itself, such as a `status` of null.
_ITEM_KEYS = {
    "reasoning": ("type", "id", "summary", "encrypted_content"),
    "message": ("type", "id", "role", "status", "content", "phase"),
    "function_call": ("type", "id", "call_id", "name", "arguments", "status"),
}
_REPLIES_KEPT = 300


def _spare(body: dict, said: _Said) -> str:
    """What of *body* this refusal is about, if the request makes sense without it."""
    for name, words in _SPARE.items():
        top, _, inner = name.partition(".")
        if not body.get(top) or (inner and inner not in body[top]):
            continue
        if said.param == name or re.search(words, said.text):
            return name
    return ""


def _without(body: dict, names: Iterable[str]) -> dict:
    body = dict(body)
    for name in names:
        top, _, inner = name.partition(".")
        if inner and isinstance(body.get(top), dict):
            body[top] = {k: v for k, v in body[top].items() if k != inner}
        if not inner or not body.get(top):
            body.pop(top, None)
    return body


def name_of(before: str, message: dict) -> str:
    """A name for a chat up to and including *message*: the same words, the same name.

    Of a reply only its words and the ids of its calls count. The engine tidies the rest.
    """
    calls = [tc.get("id") for tc in message.get("tool_calls") or []]
    content = message.get("content") or ""
    if message.get("role") == "assistant" and isinstance(content, str):
        content = "".join(content.split())
    what = [before, message.get("role"), message.get("tool_call_id"), content, calls]
    text = json.dumps(what, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _address(picture: str) -> str:
    return f"data:{picture_type(picture)};base64,{picture}"


class _Asked(NamedTuple):
    """A request that was answered."""

    response: requests.Response
    responses: bool  # whether it went to /responses
    streamed: bool
    name: str  # of the chat so far, see `name_of`


class OpenAIClient:
    """Talks to OpenAI, and to the many services that copied its API.

    There are two ways to ask. OpenAI's models since GPT-5.6 take tools only at `/responses`, so
    not one of them could be used here; everybody else copied `/chat/completions`. OpenAI is asked
    at the first and others at the second, and whoever refuses that and names the other gets it.
    """

    takes_effort = True  # "effort" and "think" among the options of a request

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
        hang_up.listen(self._session)
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )
        # What a model turned out not to take, and where it wants to be asked, once it said so.
        self._refused: dict[str, set[str]] = {}
        self._at_responses: dict[str, bool] = {}
        self._eyes = Eyes(most=20 * 1024 * 1024)
        # Replies word for word, by the name of the chat they end. A model picks up its reasoning
        # from them in the next step; the chat itself keeps only what a person reads.
        self._replies: dict[str, list[dict]] = {}
        self._keeping = threading.Lock()

    @property
    def _service(self) -> str:
        """Who answers here, for a sentence a person reads."""
        try:
            where = urlparse(self.base_url)
            host, port = where.hostname or self.base_url, where.port
        except ValueError:  # "http://localhost:123456", out of a file somebody edited by hand
            return re.sub(r"//[^/]*@", "//", self.base_url)  # never with a password in it
        if host == "openai.com" or host.endswith(".openai.com"):
            return "OpenAI"
        return f"{host}:{port}" if port else host

    def _no_answer(self, exc: Exception, began: bool = False) -> OpenAIError:
        base = "" if self._service == "OpenAI" else self.base_url
        words, retry = explain_no_answer(self._service, exc, base, began)
        return OpenAIError(words, retry=retry)

    def _ask(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        options: dict | None,
        *,
        stream: bool,
    ) -> _Asked:
        """Send a chat request; the response is a good one, or an OpenAIError says why not.

        A refusal over something the request can do without is answered by asking again without
        it, and remembered. A `temperature` alone kept every GPT-5 and GPT-6 from answering.
        """
        moved = False
        while True:
            responses = self._at_responses.get(model, self._service == "OpenAI")
            name = ""
            if responses:
                body, name = self._responses_body(model, messages, tools, options)
            else:
                body = self._chat_body(model, messages, tools, options)
            if stream:
                body["stream"] = True
                if not responses:
                    body["stream_options"] = {"include_usage": True}
            body = _without(body, self._refused.get(model, ()))
            path = "responses" if responses else "chat/completions"
            streamed, data = bool(body.get("stream")), as_bytes(body)
            try:
                r = self._session.post(
                    f"{self.base_url}/{path}",
                    data=data,
                    stream=stream,
                    timeout=patience(self.timeout),
                )
                if r.ok:
                    return _Asked(r, responses, streamed, name)
                with r:
                    status, text, headers = r.status_code, r.text[:20_000], r.headers
            except (requests.RequestException, ValueError) as e:
                # Not "from" one about a header: it repeats the key, and could end up in the log.
                raise self._no_answer(e) from (None if isinstance(e, ValueError) else e)
            said = read_error(text)
            if not moved and self._belongs_elsewhere(responses, status, said, model):
                self._at_responses[model] = not responses
                moved = True
                continue
            effort = (body.get("reasoning") or {}).get("effort")
            if effort == "none" and status == 400 and "'none'" in said.text:
                self._refused.setdefault(model, set()).add("none")
                continue
            if status in (400, 422) and (spare := _spare(body, said)):
                self._refused.setdefault(model, set()).add(spare)
                continue
            if status in (400, 404) and re.search(r"encrypted|reasoning|'rs_", said.text):
                if any(item.get("type") == "reasoning" for item in body.get("input") or ()):
                    self._replies.clear()  # it can't read its own reasoning any more: go without
                    continue
            if status in (400, 404, 415, 422, 500) and self._eyes.refused(
                model, said, messages, []
            ):
                continue
            raise refusal(OpenAIError, self._service, status, text, model, headers)

    @staticmethod
    def _belongs_elsewhere(responses: bool, status: int, said: _Said, model: str) -> bool:
        """Whether this refusal means that the other of the two addresses is the right one."""
        if not responses:
            return status in (400, 404) and "/responses" in said.text
        if "chat/completions" in said.text or "responses api" in said.text.lower():
            return status in (400, 404)
        about_model = "model" in said.names or model in said.text
        return status in (404, 405) and not about_model and "rs_" not in said.text

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def model_limits(self, model: str) -> dict:
        """What a model turned out not to be able to do."""
        return self._eyes.limits(model)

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
        """`_messages` as text alone, for Magnitude, which puts the pictures in by itself."""
        return self._messages("", [{**m, "images": None} for m in messages])

    def _tidy(self, model: str, messages: list[dict]) -> list[dict]:
        strict = self._service == "OpenAI"
        return tidy_history(messages, strict, lambda picture: self._eyes.unseen(model, picture))

    def _messages(self, model: str, messages: list[dict]) -> list[dict]:
        """Cagentic's messages as `/chat/completions` wants them."""
        out: list[dict] = []
        shown: list[dict] = []  # by tools, whose own messages can only hold text here
        for m in self._tidy(model, messages):
            role, text = m["role"], m["content"]
            pictures = [
                {"type": "image_url", "image_url": {"url": _address(p)}}
                for p in m.get("images") or ()
            ]
            if shown and role != "tool":
                out.append({"role": "user", "content": shown})
                shown = []
            if role == "tool":
                out.append({"role": role, "tool_call_id": m["tool_call_id"], "content": text})
                if pictures:
                    shown += [{"type": "text", "text": f"(From {m['name']}:)"}, *pictures]
            elif role == "assistant":
                calls = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": json.dumps(tc["function"]["arguments"]),
                        },
                    }
                    for tc in m["tool_calls"]
                ]
                out.append(
                    {"role": role, "content": text, **({"tool_calls": calls} if calls else {})}
                )
            else:
                parts = [*pictures, {"type": "text", "text": text}] if text.strip() else pictures
                if not out or out[-1]["role"] != role:
                    out.append({"role": role, "content": parts if pictures else text})
                    continue
                # Two in a row from one side, which some models don't take.
                before = out[-1]["content"]
                if isinstance(before, str) and not pictures:
                    out[-1]["content"] = f"{before}\n{text}".strip()
                else:
                    before = (
                        [{"type": "text", "text": before}] if isinstance(before, str) else before
                    )
                    out[-1]["content"] = [*before, *parts]
        return [*out, {"role": "user", "content": shown}] if shown else out

    def _chat_body(
        self, model: str, messages: list[dict], tools: list[dict] | None, options: dict | None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": self._messages(model, messages)}
        if tools:
            body["tools"] = tools
        if options and "temperature" in options:
            body["temperature"] = options["temperature"]
        return body

    def _responses_body(
        self, model: str, messages: list[dict], tools: list[dict] | None, options: dict | None
    ) -> tuple[dict[str, Any], str]:
        """The request for `/responses`, and the name of the chat so far."""
        norm = self._tidy(model, messages)
        # OpenAI keeps what is sent there for thirty days unless it is told not to.
        body: dict[str, Any] = {"model": model, "store": False}
        if len(norm) > 1 and norm[0]["role"] == "system":
            body["instructions"] = norm.pop(0)["content"]
        if tools:
            functions = [t.get("function") or {} for t in tools]
            body["tools"] = [{"type": "function", "strict": False, **fn} for fn in functions]
        if not model.startswith(_NOT_REASONING):
            body["reasoning"] = {"summary": "auto", **self._effort(model, options or {})}
        elif options and "temperature" in options:
            body["temperature"] = options["temperature"]
        name = json.dumps([model, body.get("instructions"), body.get("tools")])
        items: list[dict] = []
        for m in norm:
            name = name_of(name, m)
            items += (m["role"] == "assistant" and self._replies.get(name)) or self._items(m)
        body["input"] = items
        return body, name

    def _effort(self, model: str, options: dict) -> dict[str, str]:
        """The effort dial, and "Think before answering" when that is off. Nothing for a caller
        that says neither."""
        effort = options.get("effort")
        if options.get("think") is False:
            if "none" not in self._refused.get(model, ()):
                effort = "none"
            elif effort != "high":
                effort = "low"  # some can't be kept from thinking, only made to be short about it
        return {"effort": effort} if effort else {}

    @staticmethod
    def _items(m: dict) -> list[dict]:
        """One message of the chat as `/responses` wants it."""
        content: Any = m["content"]
        if pictures := m.get("images"):
            words = [{"type": "input_text", "text": content}] if content.strip() else []
            content = [{"type": "input_image", "image_url": _address(p)} for p in pictures] + words
        if m["role"] == "tool":
            cid = m["tool_call_id"]
            return [{"type": "function_call_output", "call_id": cid, "output": content}]
        items: list[dict] = []
        if content or m["role"] != "assistant":
            items.append({"role": m["role"], "content": content})
        for tc in m["tool_calls"]:
            fn = {**tc["function"], "arguments": json.dumps(tc["function"]["arguments"])}
            items.append({"type": "function_call", "call_id": tc["id"], **fn})
        return items

    def _keep(self, name: str, message: dict, items: list[dict]) -> None:
        """Remember a reply as it came, for the request that will follow it."""
        kept = []
        for item in items:
            keys = _ITEM_KEYS.get(str(item.get("type")))
            if keys is None or (item["type"] == "reasoning" and not item.get("encrypted_content")):
                return  # it would be refused, and half a reply isn't what the model said
            kept.append({k: item[k] for k in keys if item.get(k) is not None})
        if not any(item["type"] == "reasoning" for item in kept):
            return  # nothing in it that the chat doesn't have
        with self._keeping:
            self._replies[name_of(name, message)] = kept
            while len(self._replies) > _REPLIES_KEPT:
                del self._replies[next(iter(self._replies))]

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
        return self._whole(self._ask(model, messages, tools, options, stream=False), model)

    def short_answer(self, model: str, prompt: str, limit: int = 32) -> str:
        """A few words for the app itself, such as a chat's name, without paying for thoughts about
        it. *limit* is for local models: here what little it does think would count towards it."""
        ask = [{"role": "user", "content": prompt}]
        options = {"temperature": 0.2, "effort": "low", "think": False}
        return self.chat(model, ask, None, options).get("content") or ""

    def _whole(self, asked: _Asked, model: str) -> dict:
        try:
            data = asked.response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise OpenAIError(self._not_a_service(), retry=False)
        if asked.responses:
            if data.get("error"):
                raise refused_midway(OpenAIError, self._service, data["error"], model, "")
            message, end = self._reply_in(data, asked.name)
        else:
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            message = {
                "role": msg.get("role", "assistant"),
                "content": msg.get("content") or msg.get("refusal") or "",
                "thinking": _reasoning_in(msg),
                "tool_calls": [
                    self._call(tc.get("id"), tc.get("function") or {})
                    for tc in msg.get("tool_calls") or []
                ],
            }
            end = choice.get("finish_reason") or ""
        if end == "content_filter":
            raise declined(OpenAIError, self._service)
        usage = read_usage(data.get("usage"))
        message["usage"] = {
            "input": usage["prompt_eval_count"],
            "output": usage["eval_count"],
            "cache_read": usage["cache_read_count"],
            "cache_write": usage["cache_write_count"],
        }
        return {**message, **({"stop_reason": "length"} if end == "length" else {})}

    @staticmethod
    def _call(cid: str | None, fn: dict) -> dict:
        args = fn.get("arguments") or "{}"
        # Not {} for what can't be read: the engine answers such a call without running it.
        with contextlib.suppress(json.JSONDecodeError):
            args = json.loads(args) if isinstance(args, str) else args
        name = fn.get("name") or ""
        return {"id": cid or _make_call_id(), "function": {"name": name, "arguments": args}}

    def _reply_in(self, data: dict, name: str, streamed: str = "") -> tuple[dict, str]:
        """The message in a finished answer from `/responses`, and how it ended."""
        items = [item for item in data.get("output") or [] if isinstance(item, dict)]
        texts, thoughts = [], []
        for item in items:
            if item.get("type") == "message":
                parts = [p for p in item.get("content") or [] if isinstance(p, dict)]
                texts.append("".join(p.get("text") or p.get("refusal") or "" for p in parts))
            elif item.get("type") == "reasoning":
                parts = item.get("summary") or item.get("content") or []
                thoughts += [str(p.get("text") or "") for p in parts if isinstance(p, dict)]
        calls = [
            self._call(item.get("call_id"), item)
            for item in items
            if item.get("type") == "function_call"
        ]
        message = {
            "role": "assistant",
            "content": streamed or "\n\n".join(t for t in texts if t),
            "thinking": "\n\n".join(t for t in thoughts if t),
            "tool_calls": calls,
        }
        if data.get("status") == "incomplete":
            why = str((data.get("incomplete_details") or {}).get("reason") or "")
            return message, "length" if why == "max_output_tokens" else why
        self._keep(name, message, items)
        return message, "tool_calls" if calls else "stop"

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
        started = time.monotonic()
        asked = self._ask(model, messages, tools, options, stream=True)
        # `with` guarantees the streaming response (and its socket) is closed
        # even when the consumer stops iterating early or the stream errors,
        # so connections return to the urllib3 pool rather than leaking.
        with asked.response:
            if not asked.streamed:
                message = self._whole(asked, model)
                used = message.pop("usage")
                for kind, text in (("thinking", "thinking"), ("delta", "content")):
                    if message[text]:
                        yield (kind, message[text])
                done = {
                    "message": message,
                    "eval_count": used["output"],
                    "prompt_eval_count": used["input"],
                    "cache_read_count": used["cache_read"],
                    "cache_write_count": used["cache_write"],
                    "stop_reason": message.pop("stop_reason", "stop"),
                }
            elif asked.responses:
                done = yield from self._read_responses(asked, model)
            else:
                done = yield from self._read_chat(asked.response, model)
        if done["stop_reason"] == "content_filter":
            raise declined(OpenAIError, self._service)
        yield ("done", {**done, "total_duration_ns": int((time.monotonic() - started) * 1e9)})

    def _read_responses(self, asked: _Asked, model: str) -> Generator[tuple[str, Any], None, dict]:
        full = thinking = ""
        items: dict[int, dict] = {}
        whole: dict = {}
        understood = False
        try:
            for event in read_events(asked.response):
                understood = True
                kind = event.get("type") or ""
                if kind in ("error", "response.failed"):
                    error = (event.get("response") or event).get("error") or event
                    raise refused_midway(OpenAIError, self._service, error, model, full)
                if kind in ("response.output_text.delta", "response.refusal.delta"):
                    text = event.get("delta") or ""
                    full += text
                    yield ("delta", text)
                elif kind in (
                    "response.reasoning_summary_text.delta",
                    "response.reasoning_text.delta",
                ):
                    thought = event.get("delta") or ""
                    thinking += thought
                    yield ("thinking", thought)
                elif kind == "response.reasoning_summary_part.added" and thinking:
                    thinking += "\n\n"
                    yield ("thinking", "\n\n")
                elif kind == "response.output_item.added" and full:
                    # What it says before a tool call and its answer are messages of their own.
                    if (event.get("item") or {}).get("type") == "message":
                        full += "\n\n"
                        yield ("delta", "\n\n")
                elif kind == "response.output_item.done":
                    items[event.get("output_index", len(items))] = event.get("item") or {}
                elif kind in ("response.completed", "response.incomplete"):
                    # The last one. Read to the end all the same: a connection that is closed
                    # with something still in it can't be used for the next step.
                    whole = event.get("response") or {}
                    whole.setdefault("status", kind.partition(".")[2])
        except requests.RequestException as e:
            raise self._no_answer(e, began=True) from e
        if not understood:
            raise OpenAIError(self._not_a_service(), retry=False)
        finished = bool(whole)
        output = [items[n] for n in sorted(items)] or whole.get("output") or []
        data = {**whole, "output": output, "status": whole.get("status") or "incomplete"}
        message, end = self._reply_in(data, asked.name, streamed=full)
        if not full and message["content"]:
            yield ("delta", message["content"])
        return {
            "message": {**message, "thinking": thinking or message["thinking"]},
            **read_usage(whole.get("usage")),
            "stop_reason": end,
            **({} if finished else {"truncated": True}),
        }

    def _read_chat(
        self, r: requests.Response, model: str
    ) -> Generator[tuple[str, Any], None, dict]:
        full = thinking = ""
        tc_acc: list[dict] = []  # the calls so far, each still arriving in pieces
        by_index: dict[Any, dict] = {}
        usage: Any = None
        finish = ""
        understood = done = False
        try:
            for chunk in read_events(r):
                understood = True
                if not chunk:
                    done = True
                    break
                # The status is spent once a reply has begun, so a failure arrives as a line
                # of the stream. It was skipped, and the reply just stopped.
                if chunk.get("error"):
                    raise refused_midway(OpenAIError, self._service, chunk["error"], model, full)
                usage = chunk.get("usage") or usage
                choice = (chunk.get("choices") or [{}])[0]
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                thought = _reasoning_in(delta)
                if thought:
                    thinking += thought
                    yield ("thinking", thought)
                # A model that says no does so in a field of its own.
                text = delta.get("content") or delta.get("refusal") or ""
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
            raise self._no_answer(e, began=True) from e
        if not understood:
            raise OpenAIError(self._not_a_service(), retry=False)
        return {
            "message": {
                "role": "assistant",
                "content": full,
                "thinking": thinking,
                "tool_calls": [self._call(tc["id"], tc["function"]) for tc in tc_acc],
            },
            **read_usage(usage),
            "stop_reason": finish,
            **({} if finish or done else {"truncated": True}),
        }

    def unload(self, model: str) -> None:
        """No-op — cloud providers manage their own resources."""
