"""Find and download local models without leaving Cagentic.

The gateway's model browser is built on two catalogues and one downloader:

  * **Hugging Face** — searched live through the Hub's public JSON API, filtered
    to GGUF repositories, because GGUF is the format Ollama runs.
  * **The Ollama library** — a curated list of popular families. ollama.com has
    no search API, and scraping its HTML would break the first time the page is
    redesigned, so the list is data in this file; any name it doesn't carry can
    still be typed and pulled.
  * **Ollama does the downloading.** `ollama pull hf.co/<user>/<repo>:<quant>`
    fetches a GGUF straight from Hugging Face and registers it like any library
    model, so Cagentic needs no transformers, no llama.cpp and no new
    dependency — and a downloaded model is immediately a normal Ollama tag that
    `providers.parse_model` already routes.

Downloads run on daemon threads owned by `PullManager`, and the page polls their
progress. Polling rather than SSE because a download outlives the dialog that
started it: closing the browser tab must not cancel a 20 GB pull, and reopening
it must find the progress where it was.
"""

from __future__ import annotations

import difflib
import logging
import math
import os
import re
import threading
import time
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from datetime import date
from functools import cache, lru_cache, partial
from itertools import islice
from typing import Any, Callable, NamedTuple, Sequence
from urllib.parse import parse_qsl, quote, unquote

import requests

from . import (
    hang_up,
    hardware,
    magnitude_builds,
    pull_cleanup,
    pull_progress,
    pull_records,
    pull_repair,
)
from .fmt import fmt_bytes
from .ollama_client import model_key

_log = logging.getLogger(__name__)

HF_API = "https://huggingface.co/api"
_HF_TIMEOUT = (10.0, 20.0)
_CACHE_TTL = 120.0

# What the Hub accepts as a repo id, and what Ollama accepts as a model name.
# Both end up in a URL or a request body, so anything else is refused before it
# leaves the machine.
_REPO_RX = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
_MODEL_RX = re.compile(r"^[A-Za-z0-9][\w.\-/:]{0,199}$")

SORTS = {
    "trending": "trendingScore",
    "downloads": "downloads",
    "likes": "likes",
    "updated": "lastModified",
}

# Of the files with four bits, the first of these a repo has is what the browser recommends.
# Q4_K_M is the quality/size point both Ollama and LM Studio default to.
_PREFERRED_QUANTS = ("Q4_K_M", "UD-Q4_K_XL", "UD-Q4_K_M", "Q4_K_S", "IQ4_XS", "Q4_0")

_QUANT = (
    r"(?:(?:I|P?T|P)?Q\d(?:_[A-Z0-9]+)*|BF16|FP?16|F32|FP8|MXFP[48](?:_MOE)?|NVFP4(?:_MOE)?"
    r"|ROCMFP[A-Z0-9_]+)"
)
_QUANT_TOKEN_RX = re.compile(f"^{_QUANT}$", re.IGNORECASE)
_QUANT_IN_NAME_RX = re.compile(f"(?<![A-Z0-9]){_QUANT}(?![A-Z0-9])", re.IGNORECASE)
_DROPPED_RX = re.compile(r"Q4_0_(?:4_4|4_8|8_8)")
_OF_A_PART = frozenset({"MTP", "HEAD", "EMBD", "OUT", "ENGRAM", "PLE"})
# The quantization names Hugging Face's Ollama endpoint accepts as a tag: llama.cpp's
# file types. Anything else a filename says ("Q4_K", "FP16", "Q5_K_XXL") is refused with
# "The specified tag is not a valid quantization scheme" (Mete, Dec 2026, on a repo whose
# files end in -Q4_K.gguf), so those are pulled by their filename instead, which the same
# endpoint documents as a tag. unsloth's "UD-" dynamic quants are matched by HF as names.
_HF_TAG_QUANTS = frozenset(
    {
        "F32", "F16", "BF16",
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
        "Q2_K", "Q2_K_S", "Q3_K_S", "Q3_K_M", "Q3_K_L",
        "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K",
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_NL", "IQ4_XS",
        "TQ1_0", "TQ2_0", "MXFP4", "MXFP4_MOE",
    }
)  # fmt: skip
# What it takes as the end of a longer tag ("NEO-Q6_K_L"), asked of it in Dec 2026: these too.
_HF_SCHEMES = _HF_TAG_QUANTS | {
    "NVFP4", "NVFP4_MOE", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0",
    "Q2_K_M", "Q2_K_L", "Q2_K_XL", "Q3_K_XL", "Q4_K_XL", "Q5_K_XL",
    "Q6_K_S", "Q6_K_M", "Q6_K_L", "Q6_K_XL", "Q8_0_L", "Q8_K_XL",
}  # fmt: skip
# Ollama's own rule for the part after ":".
_LONGEST_TAG = 80
_OLLAMA_TAG_RX = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,79}$")
_SHARD_RX = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)


class HubError(RuntimeError):
    """A catalogue request failed; the message is fit to show the user."""


class NoSuchRepo(HubError):
    """Hugging Face has no such repository, or doesn't show it to everybody."""


def valid_repo(repo: str) -> bool:
    return bool(_REPO_RX.match(repo or "")) and ".." not in repo


def valid_model_name(name: str) -> bool:
    return bool(_MODEL_RX.match(name or "")) and ".." not in name


# What is around a name in a chat, a post or a terminal.
_AROUND_RX = re.compile(r"""^[`"'“”‘’(<\[]+|[`"'“”‘’)>\],;.!?]+$""")
_HUB_PAGE_RX = re.compile(
    r"(?:hf:(?://)?|(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)(?=[/?#]|$)/?)([^?#]*)\??([^#]*)",
    re.IGNORECASE,
)
_OLLAMA_PAGE_RX = re.compile(
    r"(?:https?://)?(?:www\.)?(?:registry\.)?ollama\.(?:com|ai)(?=[/?#]|$)/?([^?#]*)\??([^#]*)",
    re.IGNORECASE,
)
# Pages of the two sites, where the name of a model's maker would be.
_HUB_PAGES = frozenset(
    {"api", "blog", "chat", "collections", "datasets", "docs", "enterprise", "join", "learn"}
    | {"login", "models", "new", "organizations", "papers", "posts", "pricing", "search"}
    | {"settings", "spaces", "tasks"}
)
_OLLAMA_PAGES = frozenset(
    {"about", "blog", "cloud", "connect", "contact", "docs", "download", "library", "models"}
    | {"pricing", "privacy", "public", "search", "settings", "signin", "signup", "terms", "turbo"}
)
# What `ollama run` takes a value for: "--keepalive 5m qwen3:8b".
_WITH_A_VALUE = frozenset({"--keepalive", "--format", "--dimensions"})


def _plain_words(text: str) -> list[str]:
    # A Chinese keyboard types "ｑｗｅｎ３：８ｂ", phones make dashes long, and what is copied from
    # a web page can have characters in it that nobody sees.
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", text))
    words = text.replace("](", " ").split()  # "[Qwen 3](https://…)", from a post
    return [word for word in (_AROUND_RX.sub("", w) for w in words) if word]


def _address(page: re.Match[str], pages: frozenset[str]) -> tuple[list[str], str, dict[str, str]]:
    """The parts of an address's path, whose page it is ("" for one of *pages*), what it asks."""
    path = [part for part in unquote(page[1]).split("/") if part]
    owner = path[0] if path and path[0].lower() not in pages else ""
    return path, owner, dict(parse_qsl(page[2]))


def read_pasted(text: str) -> dict[str, str]:
    """What a text names: people paste a command or a page's address more often than a name.

    `{"hub": "owner/repo", "file": …}` for a repository on Hugging Face, with the file or its
    quantization if the text says one; `{"name": …}` for a model by Ollama's name for it; and
    `{"words": …}`, what there is to search for, when it names neither. The page has the same
    rules (`mbRead` in app.js), because it opens what was pasted before anything is asked.
    """
    words = _plain_words(text)

    def file(names: Iterable[str]) -> str:
        return next((n for n in names if n.lower().endswith(".gguf") and "*" not in n), "")

    for i, word in enumerate(words):
        repo = re.fullmatch(r"([^/:]+/[^/:]+?(-gguf)?)(?::([^/:]+))?", word, re.IGNORECASE)
        # This is how llama.cpp and Hugging Face's own tool name a repository.
        told = i and re.fullmatch(r"-hfr?|--hf-repo|download", words[i - 1])
        if repo and (repo[2] or told):
            return {"hub": repo[1], "file": repo[3] or file(words[i + 1 :])}
        page = _HUB_PAGE_RX.match(word)
        if page:
            path, owner, asks = _address(page, _HUB_PAGES)
            if not owner or len(path) < 2:
                return {"words": asks.get("search") or owner}
            name, _, tag = path[1].partition(":")
            inside = path[4:] if path[2:3] in (["blob"], ["resolve"], ["raw"]) else path[2:]
            named = file(["/".join(inside), asks.get("show_file_info", "")])
            return {"hub": f"{owner}/{name}", "file": tag or named}

    name = words[0] if len(words) == 1 else ""
    # "C:\\Users\\me>ollama run qwen3:8b", as it stands in a terminal.
    program = re.compile(r"(?:.*[\\/>])?ollama(?:\.exe)?", re.IGNORECASE)
    for i, word in enumerate(words[1:], 1):
        if word.lower() in ("run", "pull", "show", "launch") and program.fullmatch(words[i - 1]):
            after = list(zip(words[i:], words[i + 1 :]))
            if word.lower() == "launch":  # another program, with a model of Ollama's
                given = [w for before, w in after if before == "--model"]
            else:
                given = [w for b, w in after if not w.startswith("-") and b not in _WITH_A_VALUE]
            if not given:
                return {"words": ""}
            name = given[0]
            break
    page = _OLLAMA_PAGE_RX.match(name)
    if page:
        path, owner, asks = _address(page, _OLLAMA_PAGES)
        if len(path) > 1 and path[0].lower() == "library":
            name = path[1]
        elif len(path) > 1 and owner:
            name = f"{owner}/{path[1]}"
        else:
            return {"words": asks.get("q") or owner}
    if re.match(r"https?:/", name, re.IGNORECASE):  # a page of some other site
        return {"words": ""}
    name = re.sub(r"^library/", "", name, flags=re.IGNORECASE)
    return {"name": name} if name else {"words": " ".join(words)}


def clean_model_name(text: str) -> str:
    """The name to download a model by in what a person pasted; "" for a page that is no model's.

    Several words name none, but come back for who looks for them among the installed models.
    """
    words = " ".join(_plain_words(text))
    # Ollama keeps a model under the host that it was pulled from.
    if re.fullmatch(r"huggingface\.co/[^/: ]+/[^/: ]+:[^/: ]+", words, re.IGNORECASE):
        return words
    at = read_pasted(words)
    if "hub" in at:
        file = at["file"].rpartition("/")[2]
        tag = _as_tag(file if len(file) <= _LONGEST_TAG else _stem(file))
        return f"hf.co/{at['hub']}" + (f":{tag}" if tag else "")
    return at.get("name") or (words if at["words"] == words else "")


# ---------------------------------------------------------------- caching --

_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def _cached(key: str, fetch: Callable[[], Any]) -> Any:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < _CACHE_TTL:
            return hit[1]
    value = fetch()
    with _cache_lock:
        _cache[key] = (now, value)
        if len(_cache) > 256:  # a browsing session, not a crawler: keep it small
            for stale in sorted(_cache, key=lambda k: _cache[k][0])[:64]:
                _cache.pop(stale, None)
    return value


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _until_it_answers(refusal: requests.Response) -> str:
    """How long Hugging Face takes no more requests, by its own word: "3 minutes".

    It counts 500 in five minutes for everybody behind one connection, so an office or a dormitory
    can use them up together. "Try again in a minute" was mostly too soon.
    """
    told = re.search(r"(?:^|;)\s*t=(\d+)", refusal.headers.get("RateLimit", ""))
    seconds = told[1] if told else refusal.headers.get("Retry-After", "")
    minutes = -(-int(seconds) // 60) if seconds.isdecimal() else 5
    return f"{minutes} minutes" if minutes > 1 else "a minute"


def _hf_ask(url: str, params: Any = None) -> requests.Response:
    from . import __version__

    try:
        r = hang_up.get(
            url,
            params=params,
            timeout=_HF_TIMEOUT,
            headers={"User-Agent": f"cagentic/{__version__}", "Accept": "application/json"},
        )
    except requests.RequestException as exc:
        raise HubError("Couldn't reach Hugging Face. Check your internet connection.") from exc
    # Without an account a name that doesn't exist gets 401, and one that wants its terms accepted
    # answers: "private or gated" sent whoever had mistyped looking for a licence.
    if r.status_code in (401, 403, 404):
        raise NoSuchRepo("There is no such repository on Hugging Face, or it is private.")
    if r.status_code == 429:
        raise HubError(
            "Hugging Face has had too many requests from your internet connection. "
            f"Try again in {_until_it_answers(r)}."
        )
    if r.status_code != 200:
        raise HubError(f"Hugging Face returned an error ({r.status_code}).")
    return r


def _hf_get(path: str, params: Any = None) -> Any:
    try:
        r = _hf_ask(f"{HF_API}{path}", params)
        data = r.json()
        # Files are listed 1,000 at a time, each page naming the next. The limit is for a
        # repository somebody writes to all day; the longest of 3,210 had 23 pages.
        pages = 1
        while "/tree/" in path and isinstance(data, list) and pages < 30:
            following = str(r.links.get("next", {}).get("url") or "")
            if not following.startswith(f"{HF_API}/"):
                break
            r = _hf_ask(following)
            data += r.json()
            pages += 1
        return data
    except ValueError as exc:
        raise HubError("Hugging Face returned an unreadable response.") from exc


# ----------------------------------------------------------- Hugging Face --

_QUANTIZED_OF = "base_model:quantized:"

_EXPAND = (
    *("author", "downloads", "likes", "gated", "createdAt", "lastModified", "pipeline_tag"),
    *("tags", "gguf"),
    "siblings",  # the names of its files
)

# Models that aren't for chatting, by what Hugging Face says they are for. A search for "qwen3"
# offered speech, pictures and embeddings among the models, and nothing told them apart (Dec 2026).
_PURPOSES = {
    **dict.fromkeys(
        ("text-to-speech", "text-to-audio", "audio-to-audio", "automatic-speech-recognition")
        + ("audio-classification", "voice-activity-detection"),
        "sound",
    ),
    **dict.fromkeys(
        ("text-to-image", "image-to-image", "image-text-to-image", "unconditional-image-generation")
        + ("text-to-video", "image-to-video", "image-text-to-video", "video-to-video")
        + ("image-to-3d",),
        "pictures",
    ),
    **dict.fromkeys(
        ("feature-extraction", "sentence-similarity", "text-ranking", "fill-mask")
        + ("text-classification", "token-classification", "zero-shot-classification"),
        "search",
    ),
}
_CANNOT_CHAT = {
    "sound": "This is a model for speech or sound, so you can't chat with it.",
    "pictures": "This model makes pictures or videos, so you can't chat with it.",
    "search": "This model sorts text or searches it, so you can't chat with it.",
    "part": "These files are only a part that goes with another model, so you can't chat with them.",
    "layers": "This is a model cut up layer by layer, for programs that spread it over several "
    "computers. Look for the same one in whole files.",
    "small": "The file here is far too small to be the model that it is named after.",
    "none": "This repository has no GGUF files.",
    "unknown": "Nothing here says that this is a model you can talk to.",
}
# The same by words. These are in no chat model's name:
_SURE_WORDS = {
    **dict.fromkeys(("tts", "asr", "whisper"), "sound"),
    **dict.fromkeys(("embedding", "embeddings", "reranker"), "search"),
}
# These are in some ("Voice-Actor-12B"), so they count only where nothing speaks for a chat.
_LIKELY_WORDS = {
    **dict.fromkeys(("audio", "audiocpp", "speech", "voice", "music", "transcribe"), "sound"),
    **dict.fromkeys(("acestep", "diarization"), "sound"),
    **dict.fromkeys(("diffusion", "comfyui", "image", "video", "vae", "sd1"), "pictures"),
    **dict.fromkeys(("sdxl", "sd3"), "pictures"),
    **dict.fromkeys(("flux", "flux1", "flux2", "krea", "krea2", "wan", "wan2", "ltx"), "pictures"),
    **dict.fromkeys(("ltxv", "hyvid", "cosmos", "t2i", "t2v", "i2v", "ti2v"), "pictures"),
}


def _not_for_chat(item: dict, files: list[str] | None) -> str:
    """Why nobody can chat with a repository, as a key of `_CANNOT_CHAT`; "" if one can or may.

    *item* is what Hugging Face says about it, *files* the names of its GGUF files where known.
    What it is said to be for counts first, then the kind of model, then its files, and words
    only at the end: adapters carry the purpose of the model they go with, and many a good model
    has none at all.
    """
    raw = item.get("gguf")
    gguf: dict = raw if isinstance(raw, dict) else {}
    kind = str(gguf.get("architecture") or "").lower()
    purpose = str(item.get("pipeline_tag") or "")
    tags = [t.lower() for t in item.get("tags") or [] if isinstance(t, str)]
    name = _words(str(item.get("id") or "").rpartition("/")[2])

    if purpose in _PURPOSES:
        return _PURPOSES[purpose]
    if re.search("bert|embed|t5enc", kind) or gguf.get("pooling_type"):
        return "search"
    if re.search("tts|asr|whisper", kind):
        return "sound"
    if kind == "strata-ple":  # a model in pieces, for an engine of its own
        return "part"
    for word in name:
        if word in _SURE_WORDS:
            return _SURE_WORDS[word]
    talks = "conversational" in tags  # there is a template for conversations in the file
    if not talks and purpose in ("", "any-to-any", "translation"):
        for tag in tags:
            if tag in _PURPOSES:
                return _PURPOSES[tag]
    likely = ""
    if not purpose:
        words = [*_words(kind), *name, *(w for tag in tags for w in _words(tag))]
        likely = next((_LIKELY_WORDS[w] for w in words if w in _LIKELY_WORDS), "")

    # Hugging Face reads one file of a repository. A language model says how long a context it
    # takes and which token ends a text; an adapter or a steering vector doesn't.
    writes = any(gguf.get(key) for key in ("context_length", "bos_token", "eos_token"))
    # Where it read the part that sees or listens, that says nothing about the other files.
    side = kind in ("clip", "mmproj") or bool(_PART_WORDS.intersection(_words(kind)))
    if files is not None:
        whole = [f for f in files if not _is_projector(f) and not _is_helper_file(f)]
        if not whole:
            return "part" if files else "none"
        if not _uncut(whole):
            return "layers"
        # All of its files are one thing, so that is what it read: "gemma-4-12B-it-assistant" in
        # five sizes only guesses ahead for gemma-4-12B-it.
        if _is_helper_kind(kind) and len({" ".join(_name_words(f)) for f in files}) == 1:
            return "part"
        # Where it read an adapter, a model beside it has a quantization in its name.
        if kind and not writes and not side:
            parts = _PART_WORDS.difference(name, ("mtp", "fastmtp"))
            if not any(
                (quant_of(f) or _SHARD_RX.search(f)) and not parts.intersection(_words(f))
                for f in whole
            ):
                return likely or "part"
        # "llama-8b-Q4_K_M.gguf" with 0.04 billion parameters is an adapter under a model's name.
        told, named = float(gguf.get("total") or 0), _sizes_in(files[0])
        if len(files) == 1 and 0 < told and told < 0.2 * min(named, default=0):
            return "small"
    if talks or purpose:
        return ""
    if writes:
        # "MiniMax-Music3" is written down like a language model, and writes music.
        own = [*_words(kind), *(word.rstrip("0123456789") for word in name)]
        return next((_LIKELY_WORDS[word] for word in own if word in _LIKELY_WORDS), "")
    if side or _is_helper_kind(kind) or 0 < (gguf.get("total") or 0) < 1e8:
        kind = ""  # too small for a model, so it was an adapter without a sign of that in its name
    return likely or ("unknown" if kind else "")


def _repo_summary(item: dict) -> dict | None:
    repo = item.get("id") or item.get("modelId")
    if not isinstance(repo, str) or "/" not in repo:
        return None
    author, _, name = repo.partition("/")
    raw_gguf = item.get("gguf")
    gguf: dict = raw_gguf if isinstance(raw_gguf, dict) else {}
    tags = [t for t in item.get("tags") or [] if isinstance(t, str)]
    # Only "a quantization of X" makes two repositories the same model. A fine-tune, merge or
    # adapter also names what it started from, and it is a different model.
    base = next((t[len(_QUANTIZED_OF) :] for t in tags if t.startswith(_QUANTIZED_OF)), "")
    says = " ".join([name, base, *(t for t in tags if ":" not in t)])
    files = _gguf_names(item.get("siblings"), "rfilename")
    return {
        "id": repo,
        "base": base if "/" in base else "",
        "changed": bool(_CHANGED_RX.search(says)),
        "author": item.get("author") or author,
        "name": name,
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "created": item.get("createdAt") or "",
        "updated": item.get("lastModified") or item.get("createdAt") or "",
        "pipeline": item.get("pipeline_tag") or "",
        "gated": bool(item.get("gated")),
        "architecture": gguf.get("architecture") or "",
        "context_length": int(gguf.get("context_length") or 0),
        "completes": _only_completes(name, gguf, files, "conversational" in tags),
        "vision": "image-text-to-text" == item.get("pipeline_tag")
        or any(t in ("vision", "image-text-to-text", "multimodal") for t in tags)
        # SmolVLM's own page says nothing of it, and has the part that sees among its files.
        or "audio" not in f"{item.get('pipeline_tag')} {' '.join(tags)}"
        and any(map(_is_projector, files or [])),
        "cannot_chat": cannot_chat(item, files),
        # Magnitude's own, and whether a second model guesses ahead for it.
        "for_magnitude": magnitude_builds.is_ours(repo),
        "helper": magnitude_builds.has_helper(tags),
        # What Hugging Face read of a split model can be its first part, which holds next to nothing,
        # and without a size in the name nothing tells: Kimi K3 "ran well" here, with 541 GB.
        "read_whole": not any(map(_SHARD_RX.search, files or [])) or bool(_sizes_in(name)),
        # Only asked for the rows that are shown: it takes as long as all the rest of a row.
        "weight": partial(_weight, name, gguf, files or []),
    }


def _only_completes(name: str, gguf: dict, files: list[str] | None, talks: bool) -> bool:
    """Whether a model goes on with a text rather than answer it, as far as one can see.

    *talks* is whether Hugging Face found a template for conversations in the one of the *files*
    that it read. A model that everybody trains on ("Qwen3.5-9B-Base") can have one all the same.
    """
    words = _model_words(name)
    if _FAMILIES.intersection(words) and ("base" in words or {"gemma", "pt"} <= {*words}):
        return True
    kind, told = str(gguf.get("architecture") or ""), float(gguf.get("total") or 0)
    # The first part of a split model can hold next to nothing, and no template either.
    whole = len(files or ()) == 1 or told > 0.5 * min(_sizes_in(name), default=1e9)
    return not talks and whole and bool(kind) and not _is_helper_kind(kind)


def cannot_chat(item: dict, files: list[str] | None) -> str:
    """Why nobody can chat with a repository's models, as a sentence; "" if one can or may."""
    return _CANNOT_CHAT.get(_not_for_chat(item, files), "")


def _gguf_names(listing: Any, key: str) -> list[str] | None:
    """The names of the GGUF files in one of Hugging Face's file lists; None if there is no list."""
    if not isinstance(listing, list):
        return None
    names = [str(f.get(key) or "") for f in listing if isinstance(f, dict)]
    return [name for name in names if name.lower().endswith(".gguf")]


def search_hf(
    query: str = "", sort: str = "trending", limit: int = 100, tag: str = "", author: str = ""
) -> list[dict]:
    """The GGUF repositories Hugging Face finds for *query*, as it orders and understands them.

    With *tag* only those that have it, with *author* only theirs. `find` makes of it what a person
    is shown.
    """
    query = query.strip()
    sort_key = SORTS.get(sort, "trendingScore")

    def fetch() -> list[dict]:
        params: list[tuple[str, str]] = [
            ("filter", "gguf"),
            ("sort", sort_key),
            ("direction", "-1"),
            ("limit", str(limit)),
        ]
        if tag:
            params.append(("filter", tag))
        if author:
            params.append(("author", author))
        if query:
            params.append(("search", query))
        try:
            data = _hf_get("/models", params + [("expand[]", key) for key in _EXPAND])
        except HubError as exc:
            # `expand` is the newest part of this API; if the Hub ever refuses a
            # key, a plainer listing is still worth more than an error.
            if "error (400)" not in str(exc):
                raise
            data = _hf_get("/models", params)
        if not isinstance(data, list):
            raise HubError("Hugging Face returned an unexpected response.")
        return [s for s in (_repo_summary(i) for i in data if isinstance(i, dict)) if s]

    return _cached(f"search\0{query.lower()}\0{sort_key}\0{limit}\0{tag}\0{author}", fetch)


# Who puts out models of their own, and who packs everybody's. Their builds come before a
# stranger's in a search. One that is missing here is only listed further down.
_MAKERS = frozenset(
    {"01-ai", "ai-sage", "ai21labs", "aleph-alpha", "allenai", "amazon", "amazon-fmr"}
    | {"apple", "arcee-ai", "baai", "baidu", "bigcode", "bytedance-seed", "cerebras"}
    | {"cloudflare", "coherelabs", "databricks", "deepcogito", "deepseek-ai", "dots-studio"}
    | {"eleutherai", "facebook", "google", "h2oai", "huggingfaceh4", "huggingfacetb"}
    | {"ibm-granite", "ifm", "inclusionai", "internlm", "jetbrains", "kakaocorp", "kwaipilot"}
    | {"lgai-exaone", "liquidai", "llm-jp", "lmsys", "maincode", "meta-llama", "meta-models"}
    | {"microsoft", "minimaxai", "miromind-ai", "mistralai", "moonshotai", "nanbeige"}
    | {"naver-hyperclovax", "nousresearch", "nvidia", "openai", "openbmb", "openchat"}
    | {"opengvlab", "ornith-ai", "perplexity-ai", "pfnet", "poolside", "primeintellect"}
    | {"prism-ml", "qihoo360", "qwen", "rednote-hilab", "sail", "salesforce", "sarvamai"}
    | {"servicenow-ai", "skywork", "snowflake", "speakleash", "stabilityai", "stepfun-ai"}
    | {"swiss-ai", "tencent", "thinkingmachines", "thomsonreuters", "tiiuae", "tinyllama"}
    | {
        "tokyotech-llm",
        "upstage",
        "vikhyatk",
        "xai-org",
        "xiaomimimo",
        "yandex",
        "zai-org",
        "zyphra",
    }
)
_PACKERS = frozenset(
    {"angelslim", "atomicchat", "bartowski", "bullerwins", "byteshape"}
    | {"featherless-ai-quants", "gabriellarson", "gaianet", "ggml-org", "hugging-quants"}
    | {"ista-daslab", "legraphista", "lmstudio-community", "magnitudedev", "maziyarpanahi"}
    | {"mradermacher", "mudler", "mungert", "prithivmlmods", "quantfactory", "second-state"}
    | {"thebloke", "ubergarm", "unsloth", "vultr", "xylolabs"}
)
# Words in a model's name about who made it and how a build of it was packed. The model stays the
# same with them, where any other word can mean that somebody trained it on.
_MAKER_WORDS = frozenset({"nvidia", "meta", "google", "microsoft", "openai", "mistralai", "ibm"})
_PACKING = frozenset(
    {"gguf", "ggufs", "ggml", "hf", "imatrix", "imat", "i1", "ud", "mtp", "qat", "qad", "gsq"}
    | {"rco", "apex", "bnb", "gptq", "awq", "4bit", "8bit", "16bit", "int4", "int8", "dflash"}
    | {"dflash2", "dspark", "eagle3", "magnitude", "unpacked", "quant", "quants"}
    | {"quantized", "unquantized", "quantization", "quantizations"}
)
# Which release of the build it is, and what memory or context it was made for.
_EDITION_RX = re.compile(r"v\d+(?:\.\d+)*|\d+gb|\d+k|1m")
# A model whose refusals were taken out, or that was mixed from several.
_CHANGED_RX = re.compile(
    r"ablit|ablat|censor|derestrict|heret|heres[iy]|obliter|unbound|unfilter|nsfw|jailbr"
    r"|(?<![a-z])merged?(?![a-z])|mergekit",
    re.IGNORECASE,
)


def _model_words(name: str, owner: str = "") -> list[str]:
    """The words of a repository's name without its quantization, a number being one of its own.

    One person writes "Qwen 3 4B", another "Qwen3-4B" and bartowski "Qwen_Qwen3-4B-GGUF".
    """
    name = name.lower()
    before, _, after = name.partition("_")
    if after and (before == owner.lower() or before in _MAKERS):
        name = after
    words: list[str] = []
    for word in re.split(r"[^a-z0-9.]+", _QUANT_IN_NAME_RX.sub(" ", name)):
        word = word.strip(".")
        numbered = re.fullmatch(r"([a-z]{2,})(\d.*)", word) if word not in _PACKING else None
        words += numbered.groups() if numbered else [word]
    words = [word for word in words if word]
    while len(words) > 1 and words[0] in _MAKER_WORDS:  # "Meta-Llama-3.1-8B", "NVIDIA-Nemotron-3"
        del words[0]
    return words


def _added_words(repo: dict) -> list[str]:
    """What a repository's name says beyond the model that it was quantized from.

    Uncensored, merged and trained versions declare the original as their base just like a plain
    copy does, and only their name tells.
    """
    owner, _, base = str(repo.get("base") or "").partition("/")
    author = str(repo.get("author") or "")
    # Who trains a model calls it after himself ("Llama-3.1-8B-SAM"), who packs one may as well.
    packer = _model_words(author) if author.lower() in _PACKERS else ()
    known = _model_words(base, owner)
    # "gptoss" is the base's "gpt-oss".
    ends = range(1, len(known) + 1)
    known += ["".join(known[start:end]) for end in ends for start in range(end)]
    aside = {*_model_words(owner), *packer, *_PACKING, *_MAKER_WORDS, *_PACKERS}

    def explained(word: str) -> bool:
        plain = word in aside or _EDITION_RX.fullmatch(word)
        return word in known or bool(plain and not _CHANGED_RX.search(word))

    return [w for w in _model_words(str(repo.get("name") or ""), owner) if not explained(w)]


def _model_key(repo: dict) -> str:
    """The same text for all repositories that hold one model.

    That is its name without the packing. Before a changed one goes whose it is ("someone/…"):
    two people's "Qwen3-8B-Uncensored" are two models.
    """
    owner, _, name = str(repo.get("base") or "").partition("/")
    known = _MAKERS | _PACKERS
    added = bool(name and _added_words(repo))
    # Where only the tags say that it was changed, the makers' own names don't mean this one.
    if added or not name or repo.get("changed") and owner.lower() in known:
        owner, name = str(repo.get("author") or ""), str(repo.get("name") or "")
    key = "".join(word for word in _model_words(name, owner) if word not in _PACKING)
    # Who packs everybody's models calls them by their names, and may only be wrong in the base.
    own = (added or repo.get("changed")) and owner.lower() not in known
    if own or _CHANGED_RX.search(key):
        return f"{owner}/{key}".lower()
    return key or str(repo.get("id") or "").lower()


def is_hopeless(row: dict) -> bool:
    """Whether it is known of a search result that nothing of it can run on this computer."""
    return row.get("fit") in ("no", "none") or bool(row.get("unsupported"))


def group_repos(results: list[dict], first: str = "") -> list[dict]:
    """One entry per model: re-uploads of the same weights fold under a single row.

    A popular model is quantized and uploaded by a dozen accounts, and a search used to show
    all of them one after another. Repositories that hold the same model (`_model_key`) become one
    entry with the rest under `variants`, most downloaded first, so nothing is hidden for good.
    The model's own maker leads when they publish a GGUF, then who packs everybody's models, then
    the most downloaded upload. One for which Hugging Face wants an account never does while there
    is another, and neither does one that can't run on this computer, or slowly where another runs
    well: what the row says is taken for the model.
    *first*, a repository somebody asked for by name, always leads. Groups keep the position of
    their first member, so the order of *results* survives.
    """
    groups: dict[str, list[dict]] = {}
    for item in results:
        groups.setdefault(_model_key(item), []).append(item)
    out = []
    for key, members in groups.items():
        bases = [str(member.get("base") or "") for member in members]
        maker = next(filter(None, [key if "/" in key else "", *bases]), "").partition("/")[0]
        well = any(member.get("fit") == "good" for member in members)

        def rank(member: dict) -> tuple[bool, bool, bool, bool, bool, bool, int]:
            author = str(member.get("author") or "").lower()
            asked = bool(first) and str(member.get("id") or "").lower() == first.lower()
            loads = int(member.get("downloads") or 0)
            known = author in _MAKERS or author in _PACKERS
            gated, hopeless = bool(member.get("gated")), is_hopeless(member)
            slow = well and member.get("fit") == "slow"
            return not asked, gated, hopeless, slow, author != maker.lower(), not known, -loads

        ordered = sorted(members, key=rank)
        out.append({**ordered[0], "variants": [dict(m) for m in ordered[1:]]})
    return out


def _side_by_side(*questions: Callable[[], Any]) -> list[Any]:
    """The answers to several questions for Hugging Face, asked at the same time.

    In place of an answer stands the `HubError` that came instead; without any answer the first
    of them is raised. The threads are daemons, so that none holds up the app when it closes.
    """
    answers: list[Any] = [None] * len(questions)

    def ask(number: int) -> None:
        try:
            answers[number] = questions[number]()
        except Exception as exc:
            answers[number] = exc

    others = [threading.Thread(target=ask, args=(n,), daemon=True) for n in range(1, len(answers))]
    for thread in others:
        thread.start()
    ask(0)
    for thread in others:
        thread.join()
    failed = [a for a in answers if isinstance(a, Exception)]
    unexpected = [a for a in failed if not isinstance(a, HubError)]
    if unexpected or len(failed) == len(answers):
        raise (unexpected or failed)[0]
    return answers


# Families and makers, for who writes "mistal", and in "qwen3 8b for coding" for what to look for.
_FAMILIES = frozenset(
    {"aya", "bonsai", "codestral", "command", "deepseek", "devstral", "dolphin", "ernie"}
    | {"exaone", "falcon", "gemma", "gigachat", "glm", "gpt", "granite", "hermes", "hunyuan"}
    | {"inkling", "internlm", "jamba", "kimi", "laguna", "lfm", "llama", "magistral", "mimo"}
    | {"minicpm", "minimax", "ministral", "mistral", "mixtral", "muse", "nanbeige", "nemotron"}
    | {"olmo", "ornith", "oss", "phi", "pixtral", "qwen", "qwq", "seed", "smollm", "smolvlm"}
    | {"solar", "starcoder", "step", "tinyllama", "yi"}
)
# These have no files, but many a model is called after the one whose answers it learned from.
_TEACHERS = frozenset({"claude", "fable", "gemini", "grok", "haiku", "mythos", "opus", "sonnet"})
# Families that somebody can have meant who made a slip. The others are too short to tell or are
# words of their own, like "speed" for "seed".
_EASY_TO_MISTYPE = {
    *(family for family in _FAMILIES if len(family) > 3),
} - {"command", "muse", "seed", "solar", "step"}
# What is said for a family that has another name there. Only pretenders are called "ChatGPT".
_ALSO_CALLED = {
    "chatgpt": ["gpt", "oss"],
    "alibaba": ["qwen"],
    "zhipu": ["glm"],
    **dict.fromkeys(("gwen", "kwen", "quen"), ["qwen"]),
}
# Words that everybody means and no model has in its name.
# Who types "magnitude" wants what Magnitude's makers put out.
_NO_HELP = _PACKING - {"magnitude"} | {"model", "models", "ollama", "latest", "download"}
# And the ones around it: "the best model for my laptop that can code".
_AROUND = _NO_HELP | {"a", "an", "and", "any", "best", "can", "for", "good", "i", "in", "is"}
_AROUND |= {"me", "my", "of", "on", "or", "some", "that", "the", "to", "which", "with"}
# What a model can do has other words in its name, or none: "Qwen3-Coder", and most that read
# images are only called "gemma-4".
_CODES = frozenset({"code", "coder", "coding", "programming"})
_SEES = frozenset(
    {"vision", "visual", "image", "images", "picture", "pictures", "photo", "photos"}
    | {"multimodal", "vlm"}
)


def _means(word: str, typed: str, loose: bool = False) -> bool:
    """Whether a name's *word* is what was *typed*.

    A number is one of its own: "3" is also 3.2, but never "35B", and a "3B" only if nothing else
    fits (*loose*).
    """
    if word == typed or word == "e" + typed:  # "4B" is what people call "gemma-4-E4B"
        return True
    rest = word[len(typed) :]
    return (
        typed[-1].isdigit()
        and word.startswith(typed)
        and (rest.startswith(".") or loose and rest in ("b", "m"))
    )


def _relevance(repo: dict, words: list[str], loose: bool = False) -> int:
    """How well a repository's name fits what was typed.

    4 for that very model, 3 for another of that family with all the words, 2 when only a part of
    the name is meant ("Hermes-3-Llama-3.1-8B" for "llama"), 1 when a word isn't finished yet.
    Hugging Face finds a word anywhere: "Qwen4-35B" for "qwen 3".
    """
    author = str(repo.get("author") or "").lower()
    owner = str(repo.get("base") or "").partition("/")[0].lower()
    own = _model_words(str(repo["name"]), owner)
    typed = "".join(words)
    begin = next((n for n in range(1, len(own) + 1) if "".join(own[:n]) == typed), 0)
    if begin and len(words) > 1:
        rest = [w for w in own[begin:] if w not in _ASIDE and not _ASIDE_RX.fullmatch(w)]
        any_version = not any(word[-1].isdigit() for word in words)
        if all(
            _SIZE_WORD_RX.fullmatch(w)
            or _EDITION_RX.fullmatch(w)
            or any_version
            and re.fullmatch(r"\d+(?:\.\d+)?", w)
            for w in rest
        ):
            return 4

    whole = {author, *_model_words(author)}
    if repo.get("vision"):
        whole |= _SEES
    if _CODES.intersection(own):
        whole |= _CODES - {"coder"}
    makers = [name for name in (author, owner) if name in _MAKERS]
    # The "4" of "Qwen4-35B-ik-llama" is nothing for "llama 4".
    others = [w in _FAMILIES | _TEACHERS and w not in words for w in ["", *own]]
    named = [w for w, other in zip(own, others) if not other or not w[0].isdigit()]

    def has(word: str) -> bool:
        # "Devstral" is what somebody finds as well who looks for "mistral".
        made = len(word) > 2 and any(maker.startswith(word) for maker in makers)
        return made or word in whole or any(_means(w, word, loose) for w in named)

    # In "tulu-8b-uf-mean-70b" the model has the 8 billion, and learned from a larger one.
    sizes = [w for w in own if _SIZE_WORD_RX.fullmatch(w)]
    larger = bool(sizes) and any(_SIZE_WORD_RX.fullmatch(w) and w in sizes[1:] for w in words)
    if larger and sizes[0] not in words:
        return 2 if all(map(has, words)) else 0
    if begin or all(map(has, words)):
        families = [own.index(word) for word in words if word in _FAMILIES and word in own]
        its_own = not any(others[: min(families) + 1]) if families else not _FAMILIES & {*words}
        return 3 if its_own else 2
    unfinished = [word for word in words if not has(word)]
    return int(
        all(
            not word[-1].isdigit() and any(w.startswith(word) for w in (*named, *whole))
            for word in unfinished
        )
    )


def _relevances(rows: dict[str, dict], words: list[str], text: str) -> dict[str, int]:
    """`_relevance` for all *rows*, and not 0 for each of them while there is any likeness.

    5 is for a name that was typed as it stands there.
    """
    fits = {name: _relevance(row, words) for name, row in rows.items()}
    if not any(fits.values()):
        fits = {name: _relevance(row, words, loose=True) for name, row in rows.items()}
    return fits | {name: 5 for name, row in rows.items() if row["name"].lower() == text.lower()}


def _standing(repo: dict) -> int:
    """0 for a build by the maker or by one who packs everybody's models, 2 for a changed model."""
    author, maker = str(repo.get("author") or ""), str(repo.get("base") or "").partition("/")[0]
    if repo.get("changed"):
        return 2
    if repo.get("gated"):
        return 1
    if author.lower() in _MAKERS:
        return 0
    if repo.get("base") and _added_words(repo):
        return 1
    # unsloth keeps copies of the originals, and others quantize those.
    return 0 if author.lower() in _PACKERS and maker.lower() in _MAKERS | {"unsloth"} else 1


_SOME_DAY = date(2026, 1, 1).toordinal()


def _popularity(repo: dict) -> float:
    """What is downloaded of it in a month, one that is a year older counting for half.

    Programs from years ago still fetch "Mistral-7B-v0.1" every night. Who types "mistral" now
    means what came since.
    """
    try:
        born = date.fromisoformat(str(repo.get("created") or repo.get("updated") or "")[:10])
    except ValueError:
        return 0.0
    return int(repo.get("downloads") or 0) * 2.0 ** ((born.toordinal() - _SOME_DAY) / 365)


def _place(repo: dict, fit: int, words: list[str]) -> tuple:
    """What the results for some *words* are sorted by.

    The maker's and the known packagers' builds with all the words come first, then theirs with a
    word that isn't finished yet, then a stranger's, then what somebody changed. Among these goes
    what answers before what only goes on with a text, what probably runs well on this computer
    before what is slow and what doesn't run, and the very model before others of that name. For
    what is no model's name ("japanese", "roleplay") the strangers' have their turn as well, when
    people use them a lot.
    """
    # Who asks for an "abliterated" one means what somebody changed.
    standing = min(_standing(repo), 1 if _CHANGED_RX.search(" ".join(words)) else 2)
    # Another family's model with that name in it has to be far more popular to be what was meant,
    # and that it runs well here is no reason to put it first.
    popular = _popularity(repo) * (1 if fit > 2 else 0.1)
    runs = {"slow": 1, "no": 2}.get(str(repo.get("fit_guess")), 0) if fit > 2 else 2
    if fit < 2:
        group = 1 if fit and not standing else 4
    else:
        group = (0, 2, 3)[standing]
    if group == 2 and not any(map(_names_a_model, words)):
        group, fit, popular = 0, 3, popular * 0.1
    return group, fit < 5, bool(repo.get("completes")), runs, fit < 4, -popular


def _look_for(words: list[str], sort: str) -> list[partial[list[dict]]]:
    """The questions that bring what fits *words*.

    Hugging Face looks for each word anywhere in a name, so a lone "3" is also in "35B". Written
    as "qwen3" it has to stand like that, but at the beginning, which misses "google_gemma-3".
    """
    # In a search "trending" brought the variants strangers put out this week before the models
    # themselves. What most people download is what somebody who types "gemma" means.
    order = "downloads" if sort == "trending" else sort

    def texts(words: list[str]) -> list[str]:
        # Hugging Face finds a coder by "code", but not by "coding".
        apart = " ".join("code" if w in _CODES - {"coder"} else w for w in words)
        together = re.sub(r"(?<=[a-z]{2}) (?=\d(?: |$))", "", apart)
        return list(dict.fromkeys([together, apart]))

    asks = [partial(search_hf, text, order, limit=200) for text in texts(words)]
    others = [word for word in words if word not in _SEES]
    if others != words:
        text = texts(others)[0]
        asks.append(partial(search_hf, text, order, limit=200, tag="image-text-to-text"))
    return asks


def _from_magnitude(words: Sequence[str] = ()) -> list[dict]:
    """Magnitude's own builds of what the *words* mean, or all of them.

    A search brings what is downloaded most, and its newest had 1,600 downloads where the builds
    of the same model had 2.5 million: "Muse Glimmer 1.5" never showed it (Dec 2026).
    """
    try:
        rows = search_hf("", "downloads", author=magnitude_builds.OWNER)
    except HubError as exc:
        _log.info("could not look for Magnitude's builds: %s", exc)
        return []
    ours = [row for row in rows if row["for_magnitude"] and not row["cannot_chat"]]
    return [row for row in ours if not words or _relevance(row, list(words))]


def _summary_of(repo: str) -> list[dict]:
    """The row for one repository, whether it holds GGUF files or not."""
    row = _repo_summary({"id": repo, **_described(repo)})
    return [row] if row else []


def _builds_of(repo: str) -> list[dict]:
    """The repositories that say they were quantized from *repo*, the most used ones first."""
    try:
        return search_hf("", "downloads", tag=_QUANTIZED_OF + repo)
    except HubError as exc:
        _log.info("could not look for builds of %s: %s", repo, exc)
        return []


def _real_name(rows: Iterable[dict], words: list[str]) -> str:
    """The maker's repository of a model that everybody calls something else; "" if there is none.

    "Mistral 5 Nano" is "mistralai/NemoChonk-Nano-95B-A7B-Preview" on Hugging Face, and so are the
    builds of it that everybody uses. Only a few people's copies had the name one looks for (Dec
    2026), and those say what they were made from.
    """
    if words[0] not in _FAMILIES or len(words) < 2 or _CHANGED_RX.search(" ".join(words)):
        return ""
    named = [row for row in rows if "".join(_model_words(row["name"])).startswith("".join(words))]
    if not all(map(_standing, named)):
        return ""
    authors: dict[str, set[str]] = {}
    for row in named:
        authors.setdefault(row["base"], set()).add(row["author"])
    base = max(authors, key=lambda name: len(authors[name]), default="")
    if not base or base.partition("/")[0].lower() not in _MAKERS:
        return ""
    agreed = sum(row["base"] == base for row in named) * 2 >= len(named)
    return base if agreed and len(authors[base]) > 1 else ""


def _names_a_model(word: str) -> bool:
    """Whether a word that was typed is a family, a version or a size."""
    return word in _FAMILIES or word[-1].isdigit() or bool(_SIZE_WORD_RX.fullmatch(word))


def _corrected(words: list[str], likeness: float, strict: bool = False) -> list[str]:
    """What was typed, with the family that somebody meant in place of a slip of the finger.

    With *strict* only words that say something about a model stay: no "best for" in "best for
    coding".
    """
    better: list[str] = []
    for word in words:
        if _names_a_model(word) or word in _CODES or word in _SEES:
            better.append(word)
            continue
        meant = _ALSO_CALLED.get(word)
        meant = meant or difflib.get_close_matches(word, _EASY_TO_MISTYPE, n=1, cutoff=likeness)
        better += meant or ([] if strict else [word])
    return better


class Here(NamedTuple):
    """What decides whether a model runs on this computer, for lists that can't ask about each."""

    hw: hardware.Hardware
    context: int = hardware.DEFAULT_CONTEXT
    # Why nothing here can run that kind of model (its architecture, and the repository's name); ""
    # when nothing is known against it.
    cannot_run: Callable[[str, str], str] = lambda architecture, repo: ""


# The smallest model of each repository whose files were listed, in bytes; 0 for one without any.
_smallest: dict[str, int] = {}


class Listings:
    """Looks into the repositories of a search that doesn't tell whether anything in them fits.

    A search gives no sizes. Where a name has none either ("DeepSeek-V4.1-Flash"), the row looked
    like any other, and whoever opened it found that nothing in it is under 100 GB. So the files of
    such rows are listed on a thread, one after the other and only the first few: Hugging Face
    counts 500 questions in five minutes for everybody behind one address.
    """

    MOST = 12
    REST = 300.0  # seconds without a question, after one that went wrong

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: list[str] = []  # what to look into, the next one first
        self._at_it = False
        self._rests_until = 0.0

    def known(self) -> frozenset[str]:
        """The repositories whose sizes are known, to be handed to `about` after a search."""
        return frozenset(_smallest.copy())

    def about(
        self, rows: Iterable[dict], hw: hardware.Hardware, known: frozenset[str] | None = None
    ) -> bool:
        """Look into those of *rows* (see `find`) that need it; they replace the ones of the search
        before. Whether there may be more to say about them in a moment.

        *known* is what `known` said before the search. A size that came in after its row was judged
        is more to say too: without it the page stopped asking, and the row stayed without a word.
        """
        if hardware.fit(hw, 10**15) != "no":
            return False  # nothing is known about the computer, so sizes would say nothing
        # With those that are known by now: else each answer would bring the next dozen.
        doubtful = [
            row
            for row in rows
            if row["fit_doubt"]
            and not row["unsupported"]
            and (row["fit"] == "unknown" or row["id"] in _smallest)
        ]
        doubtful.sort(key=lambda r: r["fit_guess"] != "no")
        first = [row["id"] for row in doubtful][: self.MOST]
        with self._lock:
            self._open = [repo for repo in first if repo not in _smallest]
            if time.monotonic() < self._rests_until:
                self._open = []
            if self._open and not self._at_it:
                self._at_it = True
                threading.Thread(target=self._work, name="cagentic-sizes", daemon=True).start()
            news = known is not None and any(r in _smallest and r not in known for r in first)
            return bool(self._open) or news

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._open:
                    self._at_it = False
                    return
                repo = self._open[0]
            try:
                hf_files(repo)
            except NoSuchRepo:
                _smallest[repo] = 0
            except Exception:  # too many questions, or no internet: the labels can wait
                _log.info("could not look into %s", repo, exc_info=True)
                with self._lock:
                    self._open, self._rests_until = [], time.monotonic() + self.REST
                continue
            with self._lock:
                self._open = [other for other in self._open if other != repo]


def _advice(repo: str, hw: hardware.Hardware, model: dict[str, Any]) -> dict:
    """The file that the page of *repo* recommends, if its files have been listed lately."""
    with _cache_lock:
        listed = _cache.get(f"files\0{repo}")
    if not listed:
        return {}
    info = fit_quants(listed[1], hw, **model)
    return next((q for q in info["quants"] if q["model"] == info["recommended"]), {})


def _judged(rows: list[dict], here: Here) -> list[dict]:
    """*rows* with how each does on this computer, as far as one can tell from a search.

    `fit` and `fit_note` (see `hardware.verdict`) say "no" when even the smallest file is too big,
    and "none" when there is no file to download. "good" and "slow" are only said where every file
    of that size comes to it, or where the files have been listed already (see `Listings`): then it
    is what the page of the model will say. `unsupported` is why it can't run.
    `fit_guess` is how a decent copy of it probably does, which is only good for an order, and
    `fit_doubt` whether the files could still turn out to be too big. `fit_size` is how large the
    file is that `fit` speaks of, in bytes.
    """
    keys = [_model_key(row) for row in rows]
    weights = [row["weight"]() for row in rows]
    # Where Hugging Face read a file that only goes with the model, another upload of it can tell.
    known: dict[str, int] = {}
    for key, (_, likely) in zip(keys, weights):
        if likely:
            known[key] = min(likely, known.get(key, likely))
    judged = []
    for row, key, (least, likely) in zip(rows, keys, weights):
        kind = "" if _is_helper_kind(row["architecture"]) else row["architecture"]
        model = {"name": row["id"], "architecture": kind, "longest": row["context_length"]}
        # The kinds differ in the room that a conversation takes, so without one that is left out.
        model["context"] = here.context if kind else 0
        if magnitude_builds.is_ours(row["id"]):  # what Magnitude would give it, see there
            model["context"] = min(model["context"], magnitude_builds.LEAST_CONTEXT)
        # A model has a longest conversation. What has none goes with a model, whatever it is called:
        # "deepseek4-vision" said "Can't run yet" of a DeepSeek V4.1 that runs.
        why = here.cannot_run(kind, row["id"]) if kind and row["context_length"] else ""
        # What is too big stays that, also when an update of Ollama brings support for its kind.
        fit, note = "unknown", why
        measured = _smallest.get(row["id"]) or least
        verdict = hardware.verdict(here.hw, measured, **model)
        if verdict["fit"] == "no":
            fit, note = "no", re.sub(r"(?<=eeds )about", "at least", verdict["fit_note"])
        if _smallest.get(row["id"]) == 0:
            fit, note = "none", "Nothing here can be downloaded: there is no complete GGUF file."
        size = likely or known.get(key, 0)
        guess = "no" if why else hardware.fit(here.hw, size, **model)
        # The guess is parameters times bits. A real file holds more, up to half as much again:
        # Muse Glimmer 1.5 30B "fitted" with 10 GB on a computer with 16, and begins at 14.6.
        most = hardware.verdict(here.hw, size * 3 // 2, **model)
        doubt = not likely or most["fit"] in ("no", "unknown")
        if fit == "unknown" and not why:
            # A size that was read from a part which only goes with the model is not the model's,
            # and neither is that of another upload of the same name.
            whole = likely and row["read_whole"] and row["context_length"]
            sure = most if whole and most["fit"] == guess else {}
            told = _advice(row["id"], here.hw, model) or sure
            # What holds no model but parts of one, of a kind that Ollama doesn't know: "Runs well"
            # stood beside a page that says it can't run.
            part = told and kind and not row["context_length"]
            odd = here.cannot_run(kind, row["id"]) if part else ""
            if told.get("fit") in ("good", "slow") and not odd:
                fit, note = told["fit"], told["fit_note"]
                measured = int(told.get("size") or size)
        marks = {
            "fit_size": measured,
            "fit": fit,
            "fit_note": note,
            "unsupported": why,
            "fit_guess": guess,
        }
        judged.append({**row, **marks, "fit_doubt": doubt})
    return judged


def _shown(
    rows: Iterable[dict],
    sort: str,
    repo: str = "",
    fits: dict[str, int] | None = None,
    words: Sequence[str] = (),
    here: Callable[[], Here] | None = None,
) -> dict:
    """The answer of `find` for *rows*; *fits* is how well each suits the *words*, if there are any."""
    rows = list(rows)
    chat = [r for r in rows if not r["cannot_chat"] or r["id"] == repo]
    chat = _judged(chat, here()) if here else chat
    chat = [{key: value for key, value in r.items() if key != "weight"} for r in chat]
    if fits is not None:
        if sort in ("downloads", "likes", "updated"):
            chat.sort(key=lambda r: r[sort], reverse=True)
        else:
            chat.sort(key=lambda r: _place(r, fits[r["id"]], list(words)))
        chat.sort(key=lambda r: r["id"] != repo)
    shown = group_repos(chat, repo)[:30]
    for row in shown:
        row["identity"] = which_model("hf.co/" + row["id"])
    return {"results": shown, "left_out": len(rows) - len(chat)}


def find(query: str = "", sort: str = "trending", here: Callable[[], Here] | None = None) -> dict:
    """What a search on Hugging Face shows: `results`, and how many were `left_out`.

    One entry per model that one can chat with (see `group_repos`). A repository that is asked for
    by its full name or its address comes first, also when nobody can chat with it, and says so
    then (`cannot_chat`); for a model that isn't GGUF come the GGUF builds made from it. For words
    the best fitting model leads (see `_place`), unless *sort* asks for an order. *here* is asked
    once Hugging Face has answered, and with it the results say what can't run on this computer
    (see `_judged`).
    """
    at = read_pasted(query)
    text = at.get("hub") or at.get("name") or at["words"]
    repo = text.partition(":")[0]
    repo = repo if valid_repo(repo) else ""
    named = _model_words(repo.partition("/")[2] or text.replace(":", " "))
    words = [word for word in named if word not in _NO_HELP][:12]
    if not words and not repo:
        if text and not re.search(r"[a-z0-9]", text.lower()):
            return {"results": [], "left_out": 0}  # in letters that no name there has
        first = list(search_hf("", sort))
        # Somebody who opens a model from the first list hears of Magnitude's version as well.
        there, listed = {_model_key(row) for row in first}, {row["id"] for row in first}
        first += [
            row for row in _from_magnitude() if _model_key(row) in there and row["id"] not in listed
        ]
        return _shown(first, sort, here=here)

    asks = _look_for(words, sort) if words else []
    if repo:
        builds_of = partial(search_hf, "", "downloads", tag=_QUANTIZED_OF + repo)
        asks += [builds_of, partial(_summary_of, repo)]
    answers: list[list[dict]] = [
        [] if isinstance(answer, HubError) else answer for answer in _side_by_side(*asks)
    ]
    rows = {row["id"]: row for answer in answers for row in answer}
    fits = _relevances(rows, words, text)
    if repo:
        builds, itself = answers[-2:]
        if itself:
            repo = itself[0]["id"]  # it can have got another name since
            # An original has no GGUF file. What was made from it is what one can download.
            made = any(not build["cannot_chat"] for build in builds)
            if made and itself[0]["cannot_chat"] == _CANNOT_CHAT["none"]:
                del rows[repo]
        asked = {repo, *(row["id"] for row in builds)}
        close = [row for name, row in rows.items() if fits[name] or name in asked]
        return _shown(close, sort, repo, fits, words, here)
    if rows:
        for row in _from_magnitude(words):
            rows.setdefault(row["id"], row)
            fits.setdefault(row["id"], _relevance(row, words))
        original = _real_name(rows.values(), words)
        for row in _builds_of(original) if original else ():
            rows[row["id"]] = row
            fits[row["id"]] = max(3, fits.get(row["id"], 0))
        close = [row for name, row in rows.items() if fits[name]]
        found = _shown(close or rows.values(), sort, fits=fits, words=words, here=here)
        # Somebody else has made the same slip ("mistal"): his come after what was meant.
        better = _corrected(words, 0.85)
        if better == words or any(not _standing(row) for row in close):
            return found
        meant = find(" ".join(better), sort, here)
        ids = {row["id"] for row in meant["results"]}
        more = [row for row in found["results"] if row["id"] not in ids]
        return {**meant, "results": [*meant["results"], *more][:30] if close else meant["results"]}
    # Nothing at all: a slip of the finger, or words that no name has ("best for coding"). If that
    # isn't it, then no such model can do what was asked for.
    likely = _corrected(words, 0.75, strict=True)
    better = likely if likely != words else [w for w in words if _names_a_model(w)]
    if better and better != words:
        return find(" ".join(better), sort, here)
    return {"results": [], "left_out": 0}


_INCOMPLETE = "Parts of it are missing on Hugging Face, so it can't be downloaded"


def fit_quants(
    info: dict, hw: hardware.Hardware, without_pictures: bool = False, /, **model: Any
) -> dict:
    """`hf_files` output with a fit per file, and the recommendation for this computer.

    *model* is what else is known for `hardware.verdict`: the architecture, the context asked for.
    *without_pictures*: the part that sees them stays out of memory (`picture_part`), so it doesn't
    count. Returns a copy: the listing it is given is cached and shared between requests.
    """
    model["name"] = info.get("repo") or ""

    def loaded(q: dict) -> int:
        return int(q.get("size") or 0) - (int(q.get("pictures") or 0) if without_pictures else 0)

    quants = [
        {**q, **hardware.verdict(hw, loaded(q), **model)}
        if q.get("downloadable", True)
        else {**q, "fit": "unknown", "fit_note": _INCOMPLETE}
        for q in info["quants"]
    ]
    return {**info, "quants": quants, "recommended": recommended(quants)}


def mark_unreadable(info: dict, why: Callable[[str], str]) -> dict:
    """`fit_quants` output where the files that can't be opened say so and are not recommended.

    *why* gives the reason for a model name, "" when there is none.
    """
    quants = []
    for q in info["quants"]:
        reason = why(q["model"]) if q.get("downloadable", True) else ""
        # "Runs well" next to "can't run" would be nonsense, so it has no label.
        marks = {"unsupported": reason, "fit": "unknown", "fit_note": reason} if reason else {}
        quants.append({**q, **marks})
    return {**info, "quants": quants, "recommended": recommended(quants)}


def recommended(quants: list[dict]) -> str:
    """The name of the file to suggest among a repository's, "" when there is none.

    None that doesn't fit: "Recommended" stood on the smallest file of DeepSeek R1, 140 GB, on a
    laptop. And none that can't be downloaded: on a 32 GB Mac (Dec 2026) the pick was a two-file
    quant, which nothing could fetch then, and it failed on the click.
    """

    def worse(q: dict) -> tuple:
        bits, well = _bits(q), q.get("fit") == "good"
        if 3 <= bits <= 8:
            step = 0 if well else 1
        else:
            # Two bits cost so much of a model that a slow better one goes first. Where there is
            # nothing between them and 16, it was trained that way, and the 16-bit file is the
            # same model unpacked.
            step = 4 if not well else 3 if bits > 8 else 2
        # Four bits, then as many more as it takes, then three.
        rank = bits - 4 if bits >= 4 else 10 - bits
        try:
            known = _PREFERRED_QUANTS.index(q["quant"])
        except ValueError:
            known = len(_PREFERRED_QUANTS)
        # A format every engine reads before one that only some do ("NVFP4").
        usual = q["quant"].removeprefix("UD-") in _HF_TAG_QUANTS
        # The plain "Q4_K_M" before a build of it for one maker's cards.
        return step, rank, known, not usual, q.get("label") != q["quant"], -int(q["size"] or 0)

    choice = [
        q
        for q in quants
        if q.get("downloadable", True)
        and not q.get("unsupported")
        and q.get("fit") != "no"
        # A poor copy that is slow as well is nothing to recommend.
        and not (q.get("fit") == "slow" and 0 < _bits(q) < 3)
    ]
    return str(min(choice, key=worse)["model"]) if choice else ""


def _bits(q: dict) -> int:
    """How many bits a file's label says each parameter has, roughly; 0 if it doesn't."""
    label = str(q["quant"] or q.get("label") or "").upper()
    found = re.search(r"(?:^|[^A-Z0-9])(?:I?Q|S?P?TQ|PQ|BF|FP?|MXFP|NVFP)(\d+)", label)
    return int(found[1]) if found else 0


def quant_of(filename: str) -> str:
    """The quantization label in a GGUF filename ('' when there isn't one).

    'Qwen2.5-7B-Instruct-Q4_K_M.gguf' → 'Q4_K_M'; unsloth's dynamic quants keep
    their prefix ('…-UD-Q4_K_XL.gguf' → 'UD-Q4_K_XL') because a repo usually
    carries both and Ollama's tag has to pick one.
    """
    tokens = [""] + re.split(r"[.\-]", _stem(filename).upper())
    found = [i for i, token in enumerate(tokens) if _QUANT_TOKEN_RX.match(token)]
    # The last one, unless that is said to be the quantization of a part: "Q4_K_M-MTP-Q8_0".
    while len(found) > 1 and tokens[found[-1] - 1] in _OF_A_PART:
        found.pop()
    if not found:
        return ""
    return ("UD-" if tokens[found[-1] - 1] == "UD" else "") + tokens[found[-1]]


def exact_quant(name: str, said: str) -> str:
    """The quantization of a model of Ollama's, as whoever made the file calls it. *said* is Ollama's.

    Ollama goes by a number in the file, which has no entry for many of them: "unknown", or the
    nearest one that it has, so "UD-Q4_K_XL" was "Q4_K_M". For a file from Hugging Face the tag says
    which it is. A name from elsewhere anybody can have typed, so it only counts where Ollama is silent.
    """
    said = "" if said.lower() == "unknown" else said
    tagged = quant_of(name.rpartition(":")[2]) if ":" in name else ""
    hub = name.lower().startswith(("hf.co/", "huggingface.co/"))
    return tagged if tagged and (hub or not said) else said


# Files a repo ships beside the model that are not a model to chat with: draft heads for
# speculative decoding, adapters, partial files, the data a quantizer worked from.
# unsloth/Qwen4-35B-A3B-GGUF (Dec 2026) had a 240 MB `MTP/dflash-…-Q4_K_M.gguf`
# that became the "Q4_K_M" row and the recommendation, beside 35 GB split models.
# These say so in their name:
_HELPER_DIRS = frozenset(
    {"mtp", "draft", "drafts", "dflash", "dflash2", "dspark", "lora", "loras", "adapters"}
)
_HELPER_PREFIXES = ("mtp-", "dflash-", "draft-", "dspark-", "eagle-", "eagle3-", "imatrix")
_HELPER_WORDS = frozenset(
    {"draft", "drafter", "dflash", "dflash2", "dspark", "lora", "loras", "adapter"}
)
_LAYER_RX = re.compile(r"(?:^|/)(?:layers?|blk|blocks?)[-_.]?\d+(?![a-z0-9])[^/]*$", re.I)
# Tables of n-grams, as large as a model. After the quantization the same words say that a
# model has its table inside: "…-PLE-Q4" is the table, "…-IQ2_XS-PLE" the model.
_TABLE_WORDS = frozenset({"ngram", "engram", "ple"})
# Words of a part ("tokenizer-LFM2.5-Audio-…") and of whole models ("LFM2.5-Audio-…"): only a
# file much smaller than the repository's models is a part.
_PART_WORDS = frozenset(
    {"mtp", "fastmtp", "vision", "visual", "audio", "encoder", "decoder", "vocoder", "codec"}
    | {"tokenizer", "vocab", "vae", "projector", "head", "support", "talker", "token2wav", "tts"}
    | {"imatrix", "skeleton", "delta", "cvec", "direction", "directions", "steer", "steering"}
    | {"activations", "probe"}
)


# "35B" and "135M" in a name, and not the "A3B" that says how much of a mixture works at a time.
# Neither is it the "17B" of "Llama-4-Scout-17B-16E", which has 108: that is what works of it.
_SIZE_RX = re.compile(
    r"(?<![a-z0-9.])(\d+(?:\.\d+)?)([bm])(?![a-z0-9]|[-_]\d+e(?![a-z0-9]))", re.IGNORECASE
)
_TIMES = {"b": 1e9, "m": 1e6}
# A word that is a size, as in "gemma-4-E4B" too.
_SIZE_WORD_RX = re.compile(r"e?\d+(?:\.\d+)?[bm]")


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def _name_words(path: str) -> list[str]:
    """The words of a file's name up to its quantization."""
    words: list[str] = []
    for token in re.split(r"[.\-]", _stem(path)):
        if _QUANT_TOKEN_RX.match(token):
            break
        words += _words(token)
    return words


def _is_table_file(path: str) -> bool:
    """Whether a file's name says that it holds only the table of n-grams of some model."""
    *folders, name = path.lower().split("/")
    if any(_words(folder)[:1] == [w] for folder in folders for w in _TABLE_WORDS):
        return True
    words = _name_words(name)
    return any(w in _TABLE_WORDS and before != "no" for before, w in zip(["", *words], words))


def _is_projector(path: str) -> bool:
    """Whether a file is the part of a model that reads images."""
    return "mmproj" in path.lower().rsplit("/", 1)[-1]


@lru_cache(maxsize=2048)  # asked more than once for each of the 4,000 names in a search answer
def _is_helper_file(path: str) -> bool:
    """Whether a file's name says that it goes with a model and isn't one."""
    *folders, name = path.lower().split("/")
    return bool(
        _HELPER_DIRS.intersection(folders)
        or name.startswith(_HELPER_PREFIXES)
        or any(folder.startswith("patch-") for folder in folders)
        or _HELPER_WORDS.intersection(_words(_stem(name)))
        # What a quantizer worked from. "X-Q4_K_M-imatrix.gguf" is a model made with it.
        or re.search(r"(^|[._])imatrix$", _stem(name))
        or re.search(r"(^|[-._])(tokenizer|vocab)$", _stem(name))  # the words, without the model
        or _is_table_file(path)
    )


def _uncut(paths: list[str]) -> list[str]:
    """*paths* without the layers of a model that is cut into them, and what goes with those.

    Programs that spread a model over several computers have one file for each layer, and a few for
    the rest. No name says that these aren't models: "layer-00010" of Kimi K3 ran well here.
    """
    layers = {path for path in paths if _LAYER_RX.search(path)}
    if len(layers) < 8:
        return paths
    return [p for p in paths if p not in layers and (quant_of(p) or _SHARD_RX.search(p))]


def _parameters(model: dict, unlabelled: float = 16) -> float:
    """Roughly how many parameters a model's files hold, by their size and quantization."""
    quant = model["quant"]
    digit = re.search(r"\d", quant)
    if quant.endswith(("16", "32")):
        bits = float(quant[-2:])
    else:
        bits = float(digit[0]) + 0.7 if digit else unlabelled
    return model["size"] * 8 / bits


def _without_parts(models: list[dict]) -> list[dict]:
    """*models* without the files that are a part of another one: a voice, an encoder, a head."""
    largest = max(map(_parameters, models), default=0)
    if not largest:
        return models
    # A name without a quantization could be any: take the one that makes it the largest.
    shares = [_parameters(m, unlabelled=2) / largest for m in models]
    words = [set(_name_words(m["files"][0])) for m in models]
    title = set.intersection(*(w for w, share in zip(words, shares) if share >= 0.25))

    def unknown_part(own: set[str], share: float) -> bool:
        # Named after the model, with something added and a tenth of its size: a kind of part
        # that this file hasn't heard of. "R1-Distill-7B" beside "R1" names a size of its own.
        added = own - title
        size = any(re.fullmatch(r"\d+[bm]", word) for word in added)
        return bool(title and added) and title < own and share < 0.1 and not size

    def named_part(path: str, share: float) -> bool:
        return share < 0.25 and bool(_PART_WORDS.intersection(_words(path)))

    whole: list[dict] = []
    small: list[tuple[dict, set[str], float]] = []
    names: set[str] = set()
    for model, own, share in zip(models, words, shares):
        if named_part(model["files"][0], share):
            small.append((model, own, share))
        elif not unknown_part(own, share):
            whole.append(model)
            names |= own
    for model, own, share in small:
        # In a collection of different models "granite-vision-4b" is one more of them.
        folder = model["files"][0].rpartition("/")[0]
        if own - _PART_WORDS - names and share > 0.02 and not named_part(folder, share):
            whole.append(model)
    return whole


# The bits that each number takes at least, by how a quantization's name begins: what llama.cpp packs
# its numbers in, a little rounded down. None of 236 repositories had less (Dec 2026).
_LEAST_BITS = {"IQ1": 1.5, "TQ1": 1.6, "Q2_K": 2.6, "IQ3": 3.0, "Q3_K": 3.4}
# What each takes in the smallest file that is still a decent copy.
_DECENT_BITS = 3


def _least_bits(quant: str) -> float:
    quant = quant.removeprefix("UD-")
    known = [bits for start, bits in _LEAST_BITS.items() if quant.startswith(start)]
    # Not more than four: some originals have no more ("gpt-oss-20b-F16.gguf" is 5 bits).
    return known[0] if known else min(_bits({"quant": quant}) or 1, 4) * 0.95


def _weight(name: str, gguf: dict, files: list[str]) -> tuple[int, int]:
    """What the smallest model in a repository takes at least, and a decent one probably, in bytes.

    A search answer has the names of all *files*, but the size of only the one that Hugging Face
    read (*gguf*). So the first number is a limit that no file there is under, and what is too big
    by it is too big in every size. 0 is for what can't be told.
    """
    kind = str(gguf.get("architecture") or "")
    told, size = int(gguf.get("total") or 0), int(gguf.get("totalFileSize") or 0)
    if not kind or _is_helper_kind(kind):
        told = size = 0  # it read a file that only goes with the model
    models = [f for f in files if not (_is_projector(f) or _is_helper_file(f))]
    whole = {_SHARD_RX.sub("", f) for f in models}
    # By the folder, and the name without a quantization.
    bits: dict[tuple[str, str], float] = {}
    decent: dict[tuple[str, str], int] = {}
    for path in whole:
        quant = quant_of(path)
        build = path.rpartition("/")[0], _without_quant(path, quant)[2]
        bits[build] = min(bits.get(build, 16), _least_bits(quant))
        good = max(_bits({"quant": quant}), _DECENT_BITS)
        decent[build] = min(decent.get(build, 32), good)
    named = {build: _sizes_in(" ".join([name, *build])) for build in bits}
    smallest = min(map(min, filter(None, named.values())), default=0)
    if told < 0.5 * smallest and any(map(_SHARD_RX.search, models)):
        told = size = 0  # it read a small file beside a split model
    if len(whole) == 1 and size:
        return size, size
    # Where one name begins all the others, they are builds of one model, and what it read of one
    # is true of all: "DeepSeek-V4.1" has no size in its name. Else the smallest size named counts.
    names = {rest for _, rest in bits}
    if told and names and all(rest.startswith(min(names, key=len)) for rest in names):
        numbers = dict.fromkeys(bits, float(told))
    elif bits and all(named.values()):
        numbers = {build: min([*sizes, told or math.inf]) for build, sizes in named.items()}
    else:
        return 0, 0
    least = min(min(numbers[build] * bits[build] / 8 for build in bits), size or math.inf)
    return int(least), int(min(numbers[build] * decent[build] / 8 for build in bits))


def _sizes_in(name: str) -> list[float]:
    """The numbers of parameters that a name gives: 0.6e9 for "Qwen3-0.6B" or "qwen3-0_6b"."""
    name = re.sub(r"(?<![a-z0-9.])0[_-](?=\d+b)", "0.", name.lower())
    sizes = [float(number) * _TIMES[unit] for number, unit in _SIZE_RX.findall(name)]
    # "Qwen2.5-7B-Instruct-1M" reads a million tokens at once. It isn't a model of that size.
    return [size for size in sizes if size > 1e7 or max(sizes) < 1e9]


def _is_that_model(repo: str, model: dict) -> bool:
    """Whether the files are large enough to hold the model that they are named after.

    One bit for each parameter is the least there is. "Qwen4-35B-A3B" files of 0.3 MB steer that
    model, and others of 0.4 GB are a piece of it for an engine of its own.
    """
    sizes = _sizes_in(f"{repo} {model['files'][0]}")
    return not sizes or model["size"] * 8 >= min(sizes) * 0.75


def _stem(path: str) -> str:
    """A file's name without its folder, its part number and `.gguf`."""
    name = _SHARD_RX.sub("", path.rsplit("/", 1)[-1])
    return re.sub(r"\.gguf$", "", name, flags=re.IGNORECASE)


def _is_mtp(path: str) -> bool:
    return "mtp" in re.split(r"[^a-z0-9]+", _stem(path).lower())


def _tag_targets(paths: list[str]) -> Callable[[str], str]:
    """Which of a repository's *paths* Hugging Face hands to Ollama for a tag, as a function.

    Asked of the real endpoint for every file of 124 repositories (Dec 2026): it takes the
    first file, in path order, whose name *ends* in the tag, whatever its folder or case. So
    "F16" gets a BF16 file where there are both. If the first one is a part of a split model it
    refuses, though the same model may be there whole. Names with "mtp" in them are only
    considered when there is nothing else.
    """
    paths = [p for p in paths if not _is_mtp(p)] or paths
    # Names read backwards and sorted, so that all with one ending lie side by side: a
    # repository can have thousands of files, and each may need several tries.
    names = sorted((_stem(p).lower()[::-1], p) for p in paths)

    @cache
    def target(tag: str) -> str:
        ending = tag.lower()[::-1]
        found = []
        for name, path in islice(names, bisect_left(names, (ending,)), None):
            if not name.startswith(ending):
                break
            found.append(path)
        first = min(found, default="")
        return "" if _SHARD_RX.search(first) else first

    return target


def _hf_tag(model: dict, target: Callable[[str], str]) -> str:
    """The tag that makes Ollama download a *model* of one file; "" if none does.

    *target* is from `_tag_targets`.
    """
    path, quant = model["files"][0], model["quant"]
    scheme = quant.removeprefix("UD-")
    if (quant in _HF_TAG_QUANTS or quant != scheme in _HF_SCHEMES) and target(quant) == path:
        return quant
    # At the top of a repository the whole filename is a tag too, and always that file's.
    if "/" not in path and _OLLAMA_TAG_RX.match(path):
        return path
    # For the rest the end of the name is one, if it ends in the quantization: the label, or
    # as many words as it takes to have an ending no earlier file has.
    stem = _stem(path)
    if re.split(r"[.\-]", stem.upper())[-1] in _HF_SCHEMES:
        words = [m.start() for m in re.finditer(r"[^-_.]+", stem)]
        for tag in (model["label"], *(stem[at:] for at in reversed(words))):
            if _OLLAMA_TAG_RX.match(tag) and target(tag) == path:
                return tag
    return ""


def _as_tag(text: str) -> str:
    """*text* with nothing in it that Ollama refuses in a tag; "" when nothing is left."""
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-.")
    while len(tag) > _LONGEST_TAG:  # the end is where the quantization is
        tag = tag.partition("-")[2] or tag[-_LONGEST_TAG:]
    return tag.lstrip("-.")


def _own_tag(model: dict, taken: set[str]) -> str:
    """A tag for a model Ollama can't fetch by itself, so any that isn't *taken* will do."""
    path = re.sub(r"\.gguf$", "", model["files"][0], flags=re.IGNORECASE)
    for text in (model["label"], path, *(f"{path}-{n}" for n in range(2, len(taken) + 3))):
        tag = _as_tag(text)
        if tag and tag.lower() not in taken:
            return tag
    return ""


def _is_named(path: str, tag: str) -> bool:
    """Whether *tag* is the name of a file, as `clean_model_name` takes it from an address."""
    name = path.rpartition("/")[2]
    return tag.lower() in (_as_tag(name).lower(), _as_tag(_stem(name)).lower())


def _file_head(repo: str, path: str) -> bytes:
    """The first 64 KB of a file on Hugging Face, where a GGUF describes itself."""
    from . import __version__

    url = f"{HF_API.removesuffix('/api')}/{repo}/resolve/main/{quote(path)}"
    headers = {"User-Agent": f"cagentic/{__version__}", "Range": "bytes=0-65535"}
    try:
        with hang_up.get(url, headers=headers, timeout=_HF_TIMEOUT, stream=True) as r:
            return next(r.iter_content(65536), b"") if r.status_code == 206 else b""
    except requests.RequestException as exc:
        raise HubError("Couldn't reach Hugging Face. Check your internet connection.") from exc


# What Hugging Face reports when the one file it looked at goes with a model and isn't one.
_HELPER_ARCHITECTURES = frozenset(
    {"clip", "mmproj", "controlvector", "dflash", "dflash2", "eagle3", "imatrix", "strata-ple"}
)


def _is_helper_kind(architecture: str) -> bool:
    """Whether an architecture is that of a file that goes with a model: "gemma4-assistant"."""
    kind = architecture.lower()
    ends = r"(assistant|mtp|dfly|draft|engram)$"
    return kind in _HELPER_ARCHITECTURES or bool(re.search(ends, kind))


def is_kind(architecture: str) -> bool:
    """Whether an architecture is known, and that of a model rather than of a part of one."""
    return bool(architecture) and not _is_helper_kind(architecture)


def _described(repo: str) -> dict:
    """What Hugging Face says about a repository, as in a search result."""
    expand = [("expand[]", field) for field in _EXPAND]
    found = _cached(f"about\0{repo}", lambda: _hf_get(f"/models/{repo}", expand))
    return found if isinstance(found, dict) else {}


def _row_of(repo: str) -> dict:
    """What is known of a repository, as a row of a search; {} if there is no such repository.

    Most are opened from a list, and Hugging Face has said it all for that list.
    """
    now = time.monotonic()
    with _cache_lock:
        lists = [
            rows
            for key, (at, rows) in _cache.items()
            if key.startswith("search\0") and now - at < _CACHE_TTL
        ]
    known = (row for rows in lists for row in rows if row["id"] == repo)
    return next(known, None) or next(iter(_summary_of(repo)), {})


def architecture(model: str) -> str:
    """The architecture of a Hugging Face model, by its Ollama name or repository; "" if unknown."""
    match = re.match(r"^(?:(?:hf\.co|huggingface\.co)/)?([^/:]+/[^/:]+)(?::.*)?$", model, re.I)
    if not match or not valid_repo(match[1]):
        return ""
    repo = match[1]

    def fetch() -> str:
        row = _row_of(repo)
        reported = str(row.get("architecture") or "")
        if reported and row["context_length"] and not _is_helper_kind(reported):
            return reported
        listing = hf_files(repo)
        offered = [q for q in listing["quants"] if q["model"] == listing["recommended"]]
        if not offered:
            return reported
        head = _file_head(repo, offered[0]["files"][0])
        # A text (type 8) with its length before it.
        found = re.search(rb"general\.architecture\x08\0\0\0(.{8})", head, re.DOTALL)
        length = int.from_bytes(found[1], "little") if found else 0
        name = head[found.end() : found.end() + length] if found and length < 64 else b""
        return name.decode("utf-8", "replace")

    try:
        return _cached(f"architecture\0{repo}", fetch)
    except HubError as exc:
        _log.info("could not read the architecture of %s: %s", repo, exc)
        return ""


def _is_complete_set(paths: list[str]) -> bool:
    """Whether *paths* are exactly the parts 1…N of one model, by llama.cpp's naming."""
    found = [(p[: m.start()], int(m[1]), int(m[2])) for p in paths if (m := _SHARD_RX.search(p))]
    count = len(paths)
    return (
        len({name for name, _, _ in found}) == 1
        and {total for _, _, total in found} == {count}
        and sorted(number for _, number, _ in found) == list(range(1, count + 1))
    )


def _models(files: list[dict]) -> list[dict]:
    """One entry per model among a repository's *files*, the parts of a split one together.

    The quantization alone doesn't say which files belong together: a repository can hold two
    builds of one size, several models, or the same model both whole and in parts.
    """
    whole: dict[str, dict] = {}
    split: dict[str, dict[str, dict]] = {}
    for f in files:
        shard = _SHARD_RX.search(f["path"])
        name = _SHARD_RX.sub("", f["path"]).lower()
        sets = split.setdefault(name, {}) if shard else whole
        entry = sets.setdefault(
            shard[2] if shard else name,
            {"quant": quant_of(f["path"]), "size": 0, "files": [], "shared": False},
        )
        entry["size"] += f["size"]
        entry["files"].append(f["path"])
    for name, sets in split.items():
        # The same model in one file is simpler to fetch. And of two sets with one name, the
        # other is what a broken upload left behind ("…-00001-of-00006" beside seven parts).
        if name not in whole:
            whole[name] = max(
                sets.values(), key=lambda s: (_is_complete_set(s["files"]), s["size"])
            )
    for model in whole.values():
        model["files"].sort()
    return list(whole.values())


def _part_number(repo: str, path: str) -> tuple[int, int]:
    """Which part of how many a GGUF file on Hugging Face says it is; (0, 0) if it doesn't."""
    head = _file_head(repo, path)
    # llama.cpp writes both as 16-bit numbers (type 2), and counts the parts from 0.
    number = re.search(rb"split\.no\x02\0\0\0(..)", head, re.DOTALL)
    count = re.search(rb"split\.count\x02\0\0\0(..)", head, re.DOTALL)
    if not number or not count:
        return 0, 0
    return int.from_bytes(number[1], "little") + 1, int.from_bytes(count[1], "little")


def _add_shared_part(repo: str, models: list[dict], tables: list[dict]) -> None:
    """Complete the *models* whose last part is one file that serves all of them.

    Models with a table of n-grams keep that in the last part, and it is the same for every
    quantization. ISTA-DASLab's builds of Qwen4 35B, the most used GGUF repository of all in
    Dec 2026, therefore have it once, in a folder, and tell people to rename a copy. The file
    itself says which part it is. Where there are several, the smallest will do.
    """
    says = cache(lambda path: _part_number(repo, path))
    for model in models:
        parts = [m for path in model["files"] if (m := _SHARD_RX.search(path))]
        total = int(parts[0][2]) if parts else 0
        if [int(m[1]) for m in parts] != list(range(1, total)):
            continue
        for table in sorted(tables, key=lambda f: f["size"]):
            if says(table["path"]) == (total, total):
                model["files"].append(table["path"])
                model["size"] += table["size"]
                model["shared"] = True
                break


def _without_quant(path: str, quant: str) -> tuple[str, int, str]:
    """A file's name, where its *quant* stands in it, and what is left without that."""
    stem = _stem(path)
    at = stem.upper().rfind(quant) if quant else -1
    rest = stem if at < 0 else stem[:at].rstrip("-_. ") + stem[at + len(quant) :]
    return stem, at if at >= 0 else len(stem), rest.lower()


def _shared_start(names: list[str]) -> str:
    """What all *names* begin with, up to the end of a word."""
    start = os.path.commonprefix(names)
    if all(n == start or n[len(start)] in "-_. " for n in names):
        return start
    return start[: max(start.rfind(c) for c in "-_ ") + 1]


def _label(models: list[dict]) -> None:
    """Give each of a repository's *models* a `label` that no other has.

    Usually that is the quantization. Files that differ in more than that get the words that
    tell them apart as well: "Q4_0" and "QAD-Q4_0", or "earth-Q4_K_M" and "fire-Q4_K_M".
    """
    names = [_without_quant(model["files"][0], model["quant"]) for model in models]
    rests = [rest for _, _, rest in names]
    usual, count = Counter(rests).most_common(1)[0] if rests else ("", 0)
    # One file with a name of its own doesn't make the others' labels longer.
    if count * 4 < len(rests) * 3:
        usual = _shared_start(rests)
    for model, (stem, at, rest) in zip(models, names):
        words = stem[min(at, len(_shared_start([rest, usual]))) :].lstrip("-_. ")
        file = _SHARD_RX.sub("", model["files"][0].rsplit("/", 1)[-1])
        model["label"] = (model["quant"] if rest == usual else words) or file
    # The same words in two folders: the folder tells them apart, and if not, the whole path.
    for widen in (_in_folder, lambda path, _: re.sub(r"\.gguf$", "", path, flags=re.IGNORECASE)):
        taken = Counter(m["label"].lower() for m in models)
        for model in models:
            if taken[model["label"].lower()] > 1:
                model["label"] = widen(_SHARD_RX.sub("", model["files"][0]), model["label"])


def _in_folder(path: str, label: str) -> str:
    folders = [f for f in path.split("/")[:-1] if f.lower() not in ("gguf", "ggufs", "models")]
    if not folders or folders[-1].lower().endswith(label.lower()):
        return folders[-1] if folders else label
    return f"{folders[-1]}/{label}"


def _pick_projector(files: list[dict], quant: str) -> dict | None:
    """The vision part to go with a model in *quant*, the one that Hugging Face sends with it: the
    best that is no better than the model, or the smallest where all are."""

    def rank(label: str) -> float:
        return (_bits({"quant": label}) or 16) + ("BF16" in label) / 2

    best_first = sorted(files, key=lambda f: (-rank(quant_of(f["path"])), f["path"]))
    fitting = [f for f in best_first if rank(quant_of(f["path"])) <= rank(quant)]
    return next(iter(fitting or best_first[-1:]), None)


def split_files(model: str) -> dict | None:
    """What to fetch for a Hugging Face model stored in several files; None if it isn't one.

    `parts` are in order, each with `path`, `size`, `sha256` and whether it is the
    `projector` (the part that reads images).
    """
    match = re.match(r"^(?:hf\.co|huggingface\.co)/([^/:]+/[^/:]+):([^/:]+)$", model, re.I)
    if not match:
        return None
    repo, tag = match[1], match[2].lower()
    offered = [q for q in hf_files(repo)["quants"] if q["downloadable"]]
    group = next((q for q in offered if q["model"].lower() == f"hf.co/{repo}:{tag}".lower()), None)
    direct = bool(group and group["direct"])
    if group is None:
        # The address of a file names it in full, and Hugging Face takes that for a tag only where
        # the file is a whole model and lies in no folder.
        named = [q for q in offered if any(_is_named(path, tag) for path in q["files"])]
        if len(named) == 1:
            group = named[0]
            direct = group["files"][0].lower() == tag and not _SHARD_RX.search(tag)
    if group is None or direct:
        return None
    # Asked again rather than cached: these sizes and checksums decide what is accepted.
    files: dict[str, dict] = {}
    for entry in _hf_get(f"/models/{repo}/tree/main", {"recursive": "true"}):
        path = str(entry.get("path") or "") if isinstance(entry, dict) else ""
        if entry and path.lower().endswith(".gguf"):
            raw = entry.get("lfs")
            lfs: dict = raw if isinstance(raw, dict) else {}
            sha = str(lfs.get("oid") or "").removeprefix("sha256:").lower()
            files[path] = {
                "path": path,
                "size": int(lfs.get("size") or entry.get("size") or 0),
                "sha256": sha if re.fullmatch(r"[0-9a-f]{64}", sha) else "",
                "projector": False,
            }
    if any(path not in files for path in group["files"]):
        raise HubError("The files of this model changed on Hugging Face. Open its page again.")
    parts = [files[path] for path in group["files"]]
    eyes = [f for path, f in files.items() if _is_projector(path)]
    projector = _pick_projector(eyes, group["quant"])
    if projector:
        parts.append({**projector, "projector": True})
    return {"repo": repo, "parts": parts}


def hf_files(repo: str) -> dict:
    """The downloadable quantizations of one GGUF repo, with an Ollama tag each."""
    if not valid_repo(repo):
        raise HubError("That isn't a valid Hugging Face repository id.")

    def fetch() -> dict:
        tree = _hf_get(f"/models/{repo}/tree/main", {"recursive": "true"})
        if not isinstance(tree, list):
            raise HubError("Hugging Face returned an unexpected file list.")
        files: list[dict] = []
        tables: list[dict] = []
        paths: list[str] = []
        projectors: list[dict] = []
        for entry in tree:
            if not isinstance(entry, dict) or entry.get("type") != "file":
                continue
            path = str(entry.get("path") or "")
            if not path.lower().endswith(".gguf"):
                continue
            raw_lfs = entry.get("lfs")
            lfs: dict = raw_lfs if isinstance(raw_lfs, dict) else {}
            file = {"path": path, "size": int(entry.get("size") or lfs.get("size") or 0)}
            # Vision projectors ride along with the model; Ollama fetches the
            # one it needs, so they aren't a choice the user makes.
            if _is_projector(path):
                projectors.append(file)
                continue
            # Hugging Face hands out the helpers too, if a tag happens to name one first.
            paths.append(path)
            if _is_table_file(path):
                tables.append(file)
            elif not _is_helper_file(path):
                files.append(file)
        uncut = set(_uncut([file["path"] for file in files]))
        models = _without_parts(_models([file for file in files if file["path"] in uncut]))
        models = [m for m in models if _is_that_model(repo, m)]
        # llama.cpp dropped these in 2024, because it makes them from Q4_0 while it loads one.
        current = [m for m in models if not _DROPPED_RX.fullmatch(m["quant"])]
        models = current or models
        _add_shared_part(repo, models, tables)
        _label(models)
        target = _tag_targets(paths)
        for model in models:
            parts = model["files"]
            sharded = bool(_SHARD_RX.search(parts[0]))
            tag = "" if sharded else _hf_tag(model, target)
            model["split"] = len(parts) > 1
            # Whether Ollama can fetch it by itself. What it can't, Cagentic does: models in
            # parts, and files in folders that no tag reaches (`split_files`).
            model["direct"] = bool(tag)
            model["downloadable"] = not sharded or model["shared"] or _is_complete_set(parts)
            model["model"] = tag
        taken = {m["model"].lower() for m in models if m["model"]}
        for model in models:
            if not model["model"]:
                model["model"] = _own_tag(model, taken)
                taken.add(model["model"].lower())
            model["model"] = f"hf.co/{repo}:{model['model']}"
        # The part that reads images is fetched with each of them and loaded beside it. Without it
        # a file "of 15.7 GB" downloaded as 19.5 (Muse Glimmer 1.5).
        for model in models:
            projector = _pick_projector(projectors, model["quant"])
            model["pictures"] = projector["size"] if projector else 0
            model["size"] += model["pictures"]
        quants = sorted(models, key=lambda m: (m["size"], m["label"]))
        if len(_smallest) > 2000:
            _smallest.clear()
        _smallest[repo] = next((q["size"] for q in quants if q["downloadable"]), 0)
        return {
            "repo": repo,
            "url": f"https://huggingface.co/{repo}",
            "quants": quants,
            "recommended": recommended(quants),
            "vision": bool(projectors),
        }

    return _cached(f"files\0{repo}", fetch)


def repository(repo: str) -> dict:
    """`hf_files` with what else is known about the model.

    Its `architecture`, the longest context it takes (`context_length`), and why one `cannot_chat`
    with it; "" or 0 where nothing is known.
    """
    # At the same time: from a slow line, one after the other took twice as long.
    info, row = _side_by_side(partial(hf_files, repo), partial(_row_of, repo))
    if isinstance(info, HubError):
        raise info
    unknown = isinstance(row, HubError)
    if unknown:
        _log.info("could not read about %s: %s", repo, row)
        row = _repo_summary({"id": repo}) or {}
    why, longest = row.get("cannot_chat", ""), row.get("context_length", 0)
    # A whole model says how long a context it takes, and an adapter doesn't. Where the names of the
    # files give nothing away either, their size does: no model comes in less than this without it.
    small = max((q["size"] for q in info["quants"]), default=0) < 2e8
    if not why and small and row.get("architecture") and not longest and info["quants"]:
        why = _CANNOT_CHAT["part"]
    return {
        **info,
        "architecture": "" if unknown else architecture(repo),
        "context_length": longest,
        "cannot_chat": why,
        "helper": bool(row.get("helper")),
    }


# ------------------------------------------------------- Ollama library --

# Curated from ollama.com/library (Dec 2026). Each entry is a family, and `sizes` are its tags,
# pulled as `<name>:<size>`, with what each of them downloads in GB: the default 4-bit build and
# the part that reads images. For the families of this autumn that is what Hugging Face says of the
# same files. "" is a family that comes in one size without a name. Capabilities mirror the badges
# the library shows. `arch` is the kind of model Ollama reports for them, and `mixtures` the sizes
# that are mixtures of experts where the kind doesn't say so, which decides what fits. `longest` is
# the context they take at most, where that is short. Ordered by what someone setting up a local
# assistant most likely wants, not by raw popularity.
OLLAMA_LIBRARY: list[dict] = [
    {
        "name": "qwen4",
        "desc": "Alibaba's newest: long tasks, code and images, and quick for its size.",
        "sizes": {"35b-a3b": 36},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen4exp",
    },
    {
        "name": "muse-glimmer-1.5",
        "desc": "Meta's model for long tasks and code, made to fit a 24 GB graphics card.",
        "sizes": {"30b": 19},
        "caps": ["vision", "tools", "thinking"],
        "arch": "muse-glimmer",
    },
    {
        "name": "inkling-2-mini",
        "desc": "Thinking Machines' smaller model for chat, code and images, quick for its size.",
        "sizes": {"26b-a5b": 18},
        "caps": ["vision", "tools", "thinking"],
        "arch": "inkling2_loop",
    },
    {
        "name": "qwen3.8",
        "desc": "Alibaba's all-round 27B, a favourite for coding.",
        "sizes": {"27b": 18},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen35",
    },
    {
        "name": "gemma4",
        "desc": "Google's open models for chat, code and images, in sizes from laptops up.",
        "sizes": {"e2b": 7.2, "e4b": 9.6, "12b": 7.7, "26b": 18, "31b": 20},
        "caps": ["vision", "tools", "thinking"],
        "arch": "gemma4",
        "mixtures": ["26b"],
    },
    {
        "name": "qwen3.5",
        "desc": "Alibaba's all-rounders for chat, code and images, in every size.",
        "sizes": {"0.8b": 1.0, "2b": 2.7, "4b": 3.4, "9b": 6.6, "27b": 17, "35b": 24, "122b": 81},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen35",
        "mixtures": ["35b", "122b"],
    },
    {
        "name": "gpt-oss",
        "desc": "Open models for reasoning and agents from OpenAI, the makers of ChatGPT.",
        "sizes": {"20b": 14, "120b": 65},
        "caps": ["tools", "thinking"],
        "arch": "gptoss",
    },
    {
        "name": "ornith-1.5",
        "desc": "Trained to write and fix code in many steps, and strong at it for its size.",
        "sizes": {"9b": 6.7, "35b": 23, "122b": 77},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen35",
        "mixtures": ["35b", "122b"],
    },
    {
        "name": "mistral-5-nano",
        "desc": "Mistral AI's model for computers with a lot of memory, quick for its size.",
        "sizes": {"95b-a7b": 58},
        "caps": ["vision", "tools", "thinking"],
        "arch": "nemochonk",
    },
    {
        "name": "qwen3.6",
        "desc": "Alibaba's update of Qwen 3.5, better at code and at using tools.",
        "sizes": {"27b": 17, "35b": 24},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen35",
        "mixtures": ["35b"],
    },
    {
        "name": "nemotron-3.5-lightning",
        "desc": "NVIDIA's quick model for work in many steps, with tools.",
        "sizes": {"30b": 25},
        "caps": ["tools", "thinking"],
        "arch": "nemotron_h_moe",
    },
    {
        "name": "nemotron-3.5-bolt",
        "desc": "NVIDIA's 74B model, trained to be packed into 24 GB, and quick for its size.",
        "sizes": {"74b-a9b-iq2": 24},
        "caps": ["vision", "tools", "thinking"],
        "arch": "nemotron_h_moe",
    },
    {
        "name": "qwen3",
        "desc": "Alibaba's models of 2025, which can think first or answer at once.",
        "sizes": {
            **{"0.6b": 0.523, "1.7b": 1.4, "4b": 2.5, "8b": 5.2, "14b": 9.3},
            **{"30b": 19, "32b": 20, "235b": 142},
        },
        "caps": ["tools", "thinking"],
        "arch": "qwen3",
        "mixtures": ["30b", "235b"],
    },
    {
        "name": "qwen3-coder",
        "desc": "Alibaba's models for code, built for long work with tools.",
        "sizes": {"30b": 19, "480b": 290},
        "caps": ["tools"],
        "arch": "qwen3moe",
    },
    {
        "name": "ministral-3",
        "desc": "Mistral AI's small models for chat and images.",
        "sizes": {"3b": 3.0, "8b": 6.0, "14b": 9.1},
        "caps": ["vision", "tools"],
        "arch": "mistral3",
    },
    {
        "name": "devstral-small-2",
        "desc": "Mistral AI's 24B model for coding agents.",
        "sizes": {"24b": 15},
        "caps": ["vision", "tools"],
        "arch": "mistral3",
    },
    {
        "name": "granite4.2",
        "desc": "IBM's models for work with documents and tools.",
        "sizes": {"3b": 2.2, "8b": 5.4, "30b": 18},
        "caps": ["tools", "thinking"],
        "arch": "granite",
    },
    {
        "name": "lfm2.5",
        "desc": "Liquid AI's models, quick even without a graphics card.",
        "sizes": {"8b": 5.2, "24b": 14.5},
        "caps": ["tools", "thinking"],
        "arch": "lfm2moe",
    },
    {
        "name": "glm-4.7-flash",
        "desc": "Z.ai's 30B model for code and tools, quick for its size.",
        "sizes": {"": 19},
        "caps": ["tools", "thinking"],
        "arch": "deepseek2",
    },
    {
        "name": "deepseek-r1",
        "desc": "DeepSeek's open reasoning models that think before they answer.",
        "sizes": {
            **{"1.5b": 1.1, "7b": 4.7, "8b": 5.2, "14b": 9.0, "32b": 20, "70b": 43, "671b": 404},
        },
        "caps": ["tools", "thinking"],
        "arch": "qwen2",
        "mixtures": ["671b"],
    },
    {
        "name": "gemma3",
        "desc": "Google's family before Gemma 4, still good at reading images.",
        "sizes": {"270m": 0.292, "1b": 0.815, "4b": 3.3, "12b": 8.1, "27b": 17},
        "caps": ["vision"],
        "arch": "gemma3",
    },
    {
        "name": "llama3.2",
        "desc": "Meta's small models for fast answers on modest hardware.",
        "sizes": {"1b": 1.3, "3b": 2.0},
        "caps": ["tools"],
        "arch": "llama",
    },
    {
        "name": "llama3.1",
        "desc": "Meta's general-purpose family, from laptop to datacentre sizes.",
        "sizes": {"8b": 4.9, "70b": 43, "405b": 243},
        "caps": ["tools"],
        "arch": "llama",
    },
    {
        "name": "llama3.3",
        "desc": "A 70B model that performs close to far larger Llamas.",
        "sizes": {"70b": 43},
        "caps": ["tools"],
        "arch": "llama",
    },
    {
        "name": "qwen3-vl",
        "desc": "Qwen's vision-language models for images, screenshots and documents.",
        "sizes": {"2b": 1.9, "4b": 3.3, "8b": 6.1, "30b": 20, "32b": 21, "235b": 143},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen3vl",
        "mixtures": ["30b", "235b"],
    },
    {
        "name": "qwen2.5-coder",
        "desc": "Qwen 2.5 tuned for code generation and repair.",
        "sizes": {"0.5b": 0.398, "1.5b": 0.986, "3b": 1.9, "7b": 4.7, "14b": 9.0, "32b": 20},
        "caps": ["tools"],
        "arch": "qwen2",
        "longest": 32768,
    },
    {
        "name": "mistral-nemo",
        "desc": "A 12B model with a 128k context window, built with NVIDIA.",
        "sizes": {"12b": 7.1},
        "caps": ["tools"],
        "arch": "llama",
    },
    {
        "name": "mistral",
        "desc": "Mistral AI's fast, capable 7B model.",
        "sizes": {"7b": 4.4},
        "caps": ["tools"],
        "arch": "llama",
        "longest": 32768,
    },
    {
        "name": "phi4",
        "desc": "Microsoft's 14B model, strong at reasoning for its size.",
        "sizes": {"14b": 9.1},
        "caps": [],
        "arch": "phi3",
        "longest": 16384,
    },
    {
        "name": "glm-ocr",
        "desc": "Multimodal OCR for complex documents, tables and forms.",
        "sizes": {"": 2.2},
        "caps": ["vision", "tools"],
        "arch": "glmocr",
    },
    {
        "name": "minicpm-v",
        "desc": "Compact vision-language model for image understanding.",
        "sizes": {"8b": 5.5},
        "caps": ["vision"],
        "arch": "qwen2",
        "longest": 32768,
    },
    {
        "name": "smollm2",
        "desc": "Tiny models that run almost anywhere.",
        "sizes": {"135m": 0.271, "360m": 0.726, "1.7b": 1.8},
        "caps": ["tools"],
        "arch": "llama",
        "longest": 8192,
    },
    {
        "name": "dolphin3",
        "desc": "Instruction-tuned general assistant based on Llama 3.1 8B.",
        "sizes": {"8b": 4.9},
        "caps": [],
        "arch": "llama",
    },
    # What can't chat is listed only for somebody who searches for it.
    {
        "name": "nomic-embed-text",
        "desc": "Text embeddings with a large context window, for search and memory.",
        "sizes": {"": 0.274},
        "caps": ["embedding"],
        "arch": "nomic-bert",
        "longest": 2048,
    },
    {
        "name": "qwen3-embedding",
        "desc": "Qwen3-based multilingual text embeddings.",
        "sizes": {"0.6b": 0.639, "4b": 2.5, "8b": 4.7},
        "caps": ["embedding"],
        "arch": "qwen3",
    },
    {
        "name": "bge-m3",
        "desc": "BAAI's multilingual embedding model.",
        "sizes": {"567m": 1.2},
        "caps": ["embedding"],
        "arch": "bert",
        "longest": 8192,
    },
]


def _library_name(entry: dict, size: str) -> str:
    return f"{entry['name']}:{size}" if size else str(entry["name"])


def _about(entry: dict, size: str) -> int:
    """What a size of a library family downloads, in bytes. ollama.com counts in thousands."""
    return int(entry["sizes"][size] * 1e9)


def library_verdict(
    entry: dict, size: str, hw: hardware.Hardware, context: int = hardware.DEFAULT_CONTEXT
) -> dict[str, str]:
    """`hardware.verdict` for one size of a library family."""
    return hardware.verdict(hw, _about(entry, size), context=context, **_kind(entry, size))


def _kind(entry: dict, size: str) -> dict[str, Any]:
    """What `hardware` wants to know about one size of a library family beside its bytes."""
    kind = str(entry.get("arch") or "")
    if size in entry.get("mixtures", ()):
        kind += "moe"
    return {
        "name": _library_name(entry, size),
        "architecture": kind,
        "longest": int(entry.get("longest") or 0),
    }


# The general models worth suggesting in December 2026, the most capable first, by what Artificial
# Analysis measures (Mistral 5 Nano 36, Muse Glimmer 1.5 31, Qwen 4 25) and, for those it has no
# number for, by what people who run them at home report. All of them can use tools.
_BEST = (
    *("mistral-5-nano:95b-a7b", "muse-glimmer-1.5:30b", "qwen4:35b-a3b", "inkling-2-mini:26b-a5b"),
    *("qwen3.8:27b", "qwen3.6:35b", "gemma4:31b", "gemma4:26b", "qwen3.5:9b", "gpt-oss:20b"),
    *("gemma4:12b", "granite4.2:8b", "qwen3.5:4b", "gemma4:e4b", "lfm2.5:8b", "gemma4:e2b"),
    *("qwen3.5:2b", "granite4.2:3b", "qwen3.5:0.8b"),
)
# There is none for a small computer on purpose: the coding models of that size are two years old,
# and the general ones of today write better code.
_CODE = ("qwen3.8:27b", "ornith-1.5:35b", "ornith-1.5:9b")
# A download larger than this isn't the first thing to suggest, unless it fits the graphics card.
_LARGE = 40e9
# Smaller ones than this lose the thread too easily to be suggested for their speed.
_CAPABLE = 2e9


def _maker(name: str) -> str:
    match = re.match(r"[a-z]+", name)
    return match.group(0) if match else name


# What says nothing about which model it is, but which build of it.
_ASIDE = _PACKING | _MAKER_WORDS | {"it", "instruct", "chat", "latest", "preview"}
# How much of it works at a time ("A3B"), when it came out ("2512"), what it is made for ("24GB").
_ASIDE_RX = re.compile(r"a\d+(?:\.\d+)?b|\d{4}|\d+gb")


def _name_parts(name: str) -> tuple[list[str], str]:
    """The words of a model's name that say which it is, and its size."""
    name = name.lower().removeprefix("magnitude:")
    from_hub = re.match(r"(?:hf:|hf\.co/|huggingface\.co/)[^/]+/([^/:]+)", name)
    if from_hub:
        name = re.sub(r"^[a-z0-9.-]+_(?=[a-z])", "", from_hub[1])  # "google_gemma-4-31B-it-GGUF"
    elif name.startswith("local:"):
        name = name.split(":")[1]
    else:
        name = name.rsplit("/", 1)[-1]
    words, size = [], ""
    for word in re.split(r"[-:\s]+", name):
        if not size and _SIZE_WORD_RX.fullmatch(word):
            size = word
        elif (
            word not in _ASIDE and not _ASIDE_RX.fullmatch(word) and not _QUANT_TOKEN_RX.match(word)
        ):
            words.append(re.sub(r"[^a-z0-9]", "", word))
    return [word for word in words if word], size


# What the makers of a model call it on Hugging Face, and everybody else.
_BETTER_KNOWN_AS = {"nemochonknano": "mistral5nano"}


def identity(name: str) -> tuple[str, str]:
    """A model's family and size, whoever packed it and whichever engine has it.

    ("qwen4", "35b") is Ollama's "qwen4:35b-a3b", "hf.co/unsloth/Qwen4-35B-A3B-GGUF:Q8_0" and
    Magnitude's "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/….gguf". The size is "" where the name
    doesn't tell it. A changed model ("…-abliterated") is a family of its own.
    """
    words, size = _name_parts(name)
    family = "".join(words)
    return _BETTER_KNOWN_AS.get(family, family), size


def which_model(name: str, size: int = 0) -> str:
    """`identity` in one word, for the rows of every list: rows with the same one are one model.

    *size* in bytes tells which one "gemma4:latest" is, for the families of the library.
    """
    family, its_size = identity(name)
    if size and not its_size:
        for entry in OLLAMA_LIBRARY:
            if identity(entry["name"])[0] == family:
                nearest = min(entry["sizes"], key=lambda s: abs(_about(entry, s) - size))
                its_size = identity(_library_name(entry, nearest))[1]
    return f"{family} {its_size}".strip()


def _installed(entry: dict, size: str, have: Iterable[dict]) -> str:
    """What a size of a library family is called on this computer; "" if it isn't here."""
    wanted = which_model(_library_name(entry, size))
    here = (m for m in have if which_model(str(m["name"]), int(m.get("size") or 1)) == wanted)
    return str(next(here, {"name": ""})["name"])


# With nothing read from the machine, suggest what an 8 GB laptop without a graphics card
# could load. It is labelled "unknown" rather than "runs well".
_REFERENCE = hardware.Hardware(ram=8 * hardware.GB)


def recommend(
    hw: hardware.Hardware,
    context: int = hardware.DEFAULT_CONTEXT,
    have: Iterable[dict] = (),
) -> list[dict]:
    """A handful of library models picked for this machine, the main suggestion first.

    Roles: `best` (the most capable general model that runs well), `alt` (the next one from another
    maker, because models differ in voice as much as in size), `fast` (a good one that answers
    quicker), `code`, `vision` when the main pick can't read images, and `big`, a better one than
    the main pick for who has the memory and the patience. Every pick is a tag from
    `OLLAMA_LIBRARY`, judged by `hardware.verdict`, so nothing is suggested that the same page
    would then mark as too big. Of the ones among *have*, the models on this computer, `have` in
    the pick is the name there: they are nothing to suggest any more, but no lesser model takes
    their place, or the third best would be "the most capable".
    """
    known = hw.ram > 0 and not hw.elsewhere
    machine = hw if known else _REFERENCE
    entries = {_library_name(e, size): (e, size) for e in OLLAMA_LIBRARY for size in e["sizes"]}

    have = list(have)

    def here(model: str) -> str:
        return _installed(*entries[model], have)

    def runs_well(model: str) -> bool:
        return library_verdict(*entries[model], machine, context)["fit"] == "good"

    def whole(model: str) -> bool:
        kind = _kind(*entries[model])
        return hardware.in_graphics_memory(machine, about(model), context=context, **kind)

    def about(model: str) -> int:
        return _about(*entries[model])

    general = [model for model in _BEST if runs_well(model)]
    best = next((m for m in general if whole(m) or about(m) <= _LARGE), "")
    if not best:
        return []
    others = general[general.index(best) + 1 :]

    def quicker(model: str) -> bool:
        # What has a graphics card to itself is quicker than what doesn't fit it, and otherwise
        # the one that has less to read for each word is.
        if not _CAPABLE <= about(model) <= about(best):
            return False
        if machine.unified or machine.vram:
            if not whole(model):
                return False
            if not whole(best):
                return True
        work, most = (hardware.at_work(about(m), **_kind(*entries[m])) for m in (model, best))
        return work <= most / 2

    def sees(model: str) -> bool:
        return "vision" in entries[model][0]["caps"]

    fast = next(filter(quicker, others), "")
    second = [m for m in others if m != fast and _maker(m) != _maker(best)]
    alt = next((m for m in second if not here(m)), "")
    code = next((m for m in _CODE if m not in (best, alt, fast) and runs_well(m)), "")
    vision = "" if sees(best) or sees(alt or best) else next(filter(sees, others), "")
    big = general[0] if general[0] != best else ""
    goes = "stays quick" if big else "runs well"
    chosen = {
        "best": (
            best,
            f"The most capable model that {goes} on this computer. {hardware.loading(about(best))}"
            if known
            else "A safe start for most computers.",
        ),
        "alt": (alt, "The best from another maker for this computer."),
        "fast": (fast, "Answers quicker, for everyday questions."),
        "code": (code, "Trained for writing and fixing code."),
        "vision": (vision, "Sees pictures and screenshots."),
        "big": (big, hardware.patience(machine, about(big)) if big else ""),
    }
    picks = []
    for role, (model, why) in chosen.items():
        if not model:
            continue
        entry, size = entries[model]
        picks.append(
            {
                "model": model,
                "family": entry["name"],
                "role": role,
                "why": why.strip(),
                "desc": entry["desc"],
                "caps": list(entry["caps"]),
                "size": about(model),
                "have": here(model),
                **library_verdict(entry, size, hw, context),
            }
        )
    return picks


# Endings that make no difference in a search: "code", "coder" and "coding" are one word.
_ENDING_RX = re.compile(r"(?<=\w{3})(?:ings?|ers?|es?|s)$")


def _stems(text: str) -> list[str]:
    return [_ENDING_RX.sub("", word) for word in _words(text)]


def is_published(name: str) -> bool:
    """Whether a model of that name is known to be on ollama.com or Hugging Face."""
    return "/" in name or name.partition(":")[0] in {entry["name"] for entry in OLLAMA_LIBRARY}


def _in_name(word: str, name: str) -> bool:
    """Whether *word*, as somebody types it, is in the name of a library family."""
    parts = re.findall(r"[a-z]+|\d+", name)
    # "llama31", "31", "1": how the name goes on from the beginning of each word.
    rest = ["".join(parts[i:]) for i in range(len(parts))]
    inside = len(word) > 2 and any(word in part for part in parts)
    stem = _ENDING_RX.sub("", word)
    return (
        inside
        or any(r.startswith(word) for r in rest)
        or any(w.startswith(stem) for w in _stems(name))
    )


def _library_matches(query: str) -> tuple[list[dict], bool, bool]:
    """The library families that somebody can mean by *query*, the likeliest first, whether the
    model that it names is one of them, if it names one, and whether it is a slip of the finger.

    People remember "gpt oss", "Deep Seek R1" or "llama 3.1 8b" and paste commands and addresses,
    and each of those found nothing while the text had to stand in a name as it was typed.
    """
    at = read_pasted(query)
    text = f"hf.co/{at['hub']}" if "hub" in at else at.get("name") or at["words"]
    words, size = _name_parts(text)
    words = [word for word in words if word not in _AROUND]
    if not words and not size:  # words like "chat" and "google" say nothing about which it is
        words = _words(text)
        if text and not words:  # in letters that no model's name has
            return [], False, False

    def rank(entry: dict, words: list[str]) -> int | None:
        """How well *entry* fits, 0 for the very name; None when it doesn't."""
        typed = "".join(words)
        name = re.sub(r"[^a-z0-9]", "", entry["name"])
        about = _stems(" ".join([entry["desc"], *entry["caps"]]))

        def described(word: str) -> bool:
            stem = _ENDING_RX.sub("", word)
            return any(other.startswith(stem) for other in about)

        if words and all(_in_name(word, entry["name"]) for word in words):
            return 0 if name == typed else 1 if name.startswith(typed) else 2
        fits = all(_in_name(word, entry["name"]) or described(word) for word in words)
        return 3 if fits else None

    def other_size(entry: dict) -> bool:
        sizes = [identity(_library_name(entry, s))[1] for s in entry["sizes"]]
        return bool(size) and size not in sizes

    ranks = [(rank(entry, words), other_size(entry), entry) for entry in OLLAMA_LIBRARY]
    fitting = [r for r in ranks if r[0] is not None and (words or not r[1])]
    found = [entry for _, _, entry in sorted(fitting, key=lambda r: r[:2])]
    # "qwen3 8b for coding" names Qwen3 8B, whose description says nothing about coding.
    name = [w for w in _name_parts(text.lower().split(" for ")[0])[0] if w not in _AROUND]
    if name and name != words:
        own = [e for fits in range(3) for e in OLLAMA_LIBRARY if rank(e, name) == fits]
        found += [entry for entry in own if entry not in found]
    if not found and words:  # a version that there isn't: "llama 4"
        family = re.match(r"[a-z]{3,}", words[0])
        found = [e for e in OLLAMA_LIBRARY if family and e["name"].startswith(family[0])]
    # "mistral small" was answered with two others, whose descriptions have both words, as if there
    # were no Mistral Small at all.
    says = [word for word in words if _names_a_model(word) or re.search(r"\d", word)]
    named = [e for e in found if all(_in_name(w, e["name"]) for w in says) and not other_size(e)]
    listed = bool(named) or not says and not size
    found = named + [e for e in found if e not in named]
    slip = False
    if not found:  # "qwem3"
        names = {re.sub(r"[^a-z0-9]", "", e["name"]): e for e in OLLAMA_LIBRARY}
        near = difflib.get_close_matches("".join(name or words), names, n=3, cutoff=0.75)
        found = [names[n] for n in near]
        # Mixtral and SmolVLM2 are models of their own, however much they look like one of these.
        known = any(re.sub(r"\d.*", "", word) in _FAMILIES for word in words)
        listed = slip = bool(found) and not known
    # Nobody can chat with an embedding model: they are for who asks for nothing else.
    return [entry for entry in found if "embedding" not in entry["caps"]] or found, listed, slip


def search_library(
    query: str = "",
    hw: hardware.Hardware | None = None,
    context: int = hardware.DEFAULT_CONTEXT,
) -> list[dict]:
    """The library families that fit *query* by name, then by description, judged for *hw*.

    `about` (bytes), `fits` and `fit_notes` have an answer for every size, under "" for a family
    without named ones, `best` is the largest model that runs well, and `asked` the size that
    *query* names. `only_close` says that *query* names a model which isn't in the list, and that
    these come closest; `slip`, that nothing is called what was typed, and that it looks like these.
    """
    at = read_pasted(query)
    size = _name_parts(at.get("name") or at.get("words") or "")[1]
    out = []
    found, listed, slip = _library_matches(query)
    for entry in found:
        verdicts = {
            s: library_verdict(entry, s, hw or hardware.Hardware(), context) for s in entry["sizes"]
        }
        good = [size for size, verdict in verdicts.items() if verdict["fit"] == "good"]
        out.append(
            {
                **{key: entry[key] for key in ("name", "desc", "caps")},
                "sizes": [size for size in entry["sizes"] if size],
                "identities": {s: which_model(_library_name(entry, s)) for s in entry["sizes"]},
                "about": {size: _about(entry, size) for size in entry["sizes"]},
                "fits": {size: verdict["fit"] for size, verdict in verdicts.items()},
                "fit_notes": {size: verdict["fit_note"] for size, verdict in verdicts.items()},
                "best": good[-1] if good else "",
                "asked": next(
                    (s for s in entry["sizes"] if size == identity(_library_name(entry, s))[1]), ""
                )
                if size
                else "",
                "only_close": not listed,
                "slip": slip,
                "url": f"https://ollama.com/library/{entry['name']}",
            }
        )
    if not query.strip():  # to look around in: on a laptop it began with what can't run there
        out.sort(key=lambda row: set(row["fits"].values()) == {"no"})
    return out


# ----------------------------------------------------------- downloads --


class _Interrupted(Exception):
    """Ollama's stream ended without "success": it closed, crashed or restarted."""


class _Silence(Exception):
    """The registry has not said what the model is made of, and Ollama would wait for ever."""


# Whether what stopped a download passes without anybody doing something about it.
# WAIT: it does, once the line, the server or Ollama is back, so wait as long as that takes.
WAIT = "wait"
# IN_THE_WAY: before anything has arrived, it is for the person to settle. Half a model later it is
# a hotel's sign-in page or a VPN just switched on, and waiting beats throwing that half away.
IN_THE_WAY = "in the way"
# PERHAPS: worth a few tries, and once something has arrived, worth waiting for too.
PERHAPS = "perhaps"
# DAMAGED: the file is fetched again from its start, so not over and over.
DAMAGED = "damaged"
STAYS = "stays"


class PullProblem(NamedTuple):
    """Why a download stopped. Decided once, by `pull_problem`, and never read off the words
    later. An exception can bring its own as `problem`."""

    text: str  # for the person
    passes: str = STAYS
    can_retry: bool = True  # False: trying again can't help, whatever the person does first


class _Elsewhere(Exception):
    problem = PullProblem(
        "Another Cagentic, such as one in a terminal, is downloading this model already.", WAIT
    )


class _Unlisted(Exception):
    """Ollama refuses a model for being in several files, and nobody can say which ones."""

    problem = PullProblem(
        "Hugging Face doesn't say at the moment which files this model is made of.", WAIT
    )


def pull_key(model: str) -> str:
    """One key per model, however it is written: each spelling used to be a download of its own."""
    return model_key(model).replace("huggingface.co/", "hf.co/", 1)


def _own_name(model: str) -> str:
    """The name to download *model* by, which is the one Ollama then lists it by."""
    name = re.sub(r"^huggingface\.co/", "hf.co/", model, flags=re.IGNORECASE)
    name = re.sub(r"^(?:registry\.ollama\.ai/)?(?:library/)?", "", name, flags=re.IGNORECASE)
    if "/" in name:
        return name
    # Ollama's own library is all small letters, but for the end of a tag ("8b-instruct-q4_K_M").
    base, colon, tag = name.partition(":")
    return base.lower() + colon + (tag.lower() if re.fullmatch(r"[\d.]+[BM]", tag) else tag)


def in_order(rows: list[dict]) -> list[dict]:
    """Downloads as they are listed: what is going on, what went wrong, what is ready."""
    states = ("running", "error", "done", "cancelled")
    return sorted(rows, key=lambda row: (states.index(row["state"]), -row["started"]))


# What a running download is at, where the row's words depend on how long that has taken.
LOOKING = "looking"  # asking what the model is made of
MOVING = "moving"  # its bytes come in
WAITING = "waiting"  # for the next try
BUSY = "busy"  # with something that needs no line: its status is what was written there

OUT_OF_REACH = "Cancelled. Ollama keeps what had arrived, in a folder that Cagentic can't change."


class _Run:
    """One download from the click to its end: what its worker knows and the page doesn't need.

    A cancel and a quick new start are two runs of one model, and only the newer one may
    touch the row the page sees.
    """

    def __init__(self, model: str, anyway: bool) -> None:
        self.model = model
        self.key = pull_key(model)
        self.anyway = anyway
        self.cancel = threading.Event()
        self.nudge = threading.Event()  # ends the wait before the next try
        self.call = hang_up.Call()  # the connection it is on: a cancel hangs up
        self.client: Any = None  # the Ollama it goes through, wherever the settings point by now
        self.at = BUSY
        self.meter = pull_progress.Meter()
        # Ollama reports progress per layer (digest). Summing every layer it has
        # mentioned gives one bar that only moves forward, instead of a bar that
        # refills for each blob. It lives across retries for the same reason.
        self.layers: dict[str, tuple[int, int]] = {}
        self.plan: pull_repair.Plan | None = None  # every file and its size, if that is known
        # The files, when Cagentic fetches them itself; False once it is clear that Ollama does.
        self.parts: Any = None
        self.whole = False  # the total is of every file, not of those mentioned so far
        self.before: set[str] = set()  # files of it that were on this computer already
        self.here = 0  # bytes that have arrived and would be lost
        self.problem: PullProblem | None = None  # what it is waiting out
        self.failures = 0  # in a row, without anything new arriving
        self.damaged: Counter[str] = Counter()  # by file, how often it arrived damaged
        self.next_try = 0.0
        self.away_since = 0.0  # when Ollama stopped answering
        self.missing = ""  # why Cagentic can't start it: it isn't installed, or runs elsewhere
        self.no_start = ""  # why it isn't there although it was started
        self.left_alone = 0.0  # until when it may be on its way by itself
        self.woke_ollama = False
        # Whether the model was installed before this download; None if Ollama can't say.
        self.had: bool | None = None
        # Every byte is here. From now on Ollama sees it through, whoever hangs up.
        self.finishing = False
        self.installed = False  # and now it has: only our own check is left
        self.removed = False  # something of it had arrived, and was deleted again
        self.cut_off = False  # nobody stopped it: Cagentic is closing
        self.resumed = False  # and this one sees it through after the next start
        self.shared = False  # another Cagentic was seen downloading it too
        self.left_to = False  # and it went on with it when this one was cancelled
        # So much was missing when it was cancelled that Ollama can't have had all of it.
        self.far_off = False
        self.up_to_date = False  # it is installed, and nothing has to be fetched
        self.over = False
        self.thread: threading.Thread | None = None

    def stop(self) -> None:
        """End it at once, whatever it is waiting for."""
        self.cancel.set()
        self.nudge.set()
        if not self.finishing:  # then Ollama goes on by itself, and is followed to the end
            self.call.hang_up()

    def progress(self) -> dict[str, int]:
        done, sizes = zip(*self.layers.values()) if self.layers else ((), ())
        return {"completed": sum(done), "total": sum(sizes)}

    def all_here(self) -> dict[str, int]:
        """The same once Ollama has every byte, whether it mentioned each file or not."""
        total = self.progress()["total"]
        return {"completed": total, "total": total}

    def count(self, digest: str, done: int, size: int, began: dict[str, int]) -> bool:
        """Note how far a file is; whether anything has arrived since this connection *began*."""
        self.layers[digest] = (done, size)
        began.setdefault(digest, done)  # what is here when it is first mentioned came earlier
        self.here = sum(d for name, (d, _) in self.layers.items() if name not in self.before)
        arrived = sum(self.layers[name][0] - first for name, first in began.items())
        self.meter.count(arrived)
        return arrived > 0


def _host_of(client: Any) -> str:
    return str(getattr(client, "host", ""))


class PullManager:
    """Ollama pulls running in the background, with progress the page can poll.

    `client_factory` returns an object with `pull_stream(name)` — the real
    OllamaClient in the gateway, a fake in tests. `on_change` runs after a pull
    finishes successfully, so the gateway can refresh its model list.

    Downloads fail for many reasons and most of them pass (Dec 2026: a Windows
    user hit "a plethora" of errors). A line that is gone, a server with problems, a
    rate limit or an Ollama that isn't there are waited out, however long that takes:
    ending the download would delete what has arrived (`track`, see `pull_cleanup`), and
    until Dec 2026 a night's download was given up on after a minute without internet.
    Ollama keeps the files it has, so every new try continues. What can't pass by waiting
    (no such model, a full disk, an Ollama too old for the model) fails at once with a
    sentence saying what to do. `pull_problem` tells one from the other.
    A download that was cancelled or has failed leaves nothing on the disk.
    `ensure_ollama`, when given, is asked to start Ollama when nothing answers. It returns "" once
    Ollama does, else why it doesn't, as a sentence for the person. `cannot_start` only looks, and
    says why there is nothing to start: Ollama isn't installed, or runs on another computer.
    `plan` says what a model is made of before any of it is fetched, and `repair` is called when
    Ollama trips over its own damaged leftovers (it returns whether it fixed any): see
    `pull_repair`.
    `split` returns the files of a model that Ollama can't pull by itself, because it is stored
    in several, with a `download()` of their own, and None for any other: see `split_models`.
    `check` says why a model can't run here ("" if it can), before gigabytes are spent on
    finding out; `start(anyway=True)` skips it.
    `track` returns the `pull_cleanup.Unfinished` that notes a download's files.
    `on_ready` is told the name of a model that can be used now, just before its row says so.
    `records` writes down what runs, so that the next start can say what this one's end cut off.
    `ollama_downloads` puts all of these together for a real Ollama.
    """

    ENGINE = "Ollama"  # `local_models.Downloads` is the same for Magnitude
    # Seconds a row stays once it is over. A failed one stays until it is dismissed or retried:
    # a download left running used to fail and be gone, reason and all, by the time anyone
    # looked. "Ready to use" went after five minutes, so nobody who had left the computer with
    # it saw that either.
    KEEP = {"cancelled": 300.0, "done": 12 * 3600.0}
    LOOK_EVERY = 5.0  # seconds between two looks whether finished models are still installed
    # Seconds before each new try. The last one repeats for as long as it takes; what may not
    # pass at all gets this many tries. A try costs one small request.
    RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0, 15.0, 15.0)
    # Whether Ollama is back is asked more often: it is on this computer, and the row says that it
    # isn't running to somebody who may just have opened it.
    SOON = 3.0
    # Seconds one that was here a moment ago gets to come back by itself. It restarts to update.
    COMES_BACK = 25.0
    # And one that has only just been installed: its setup is still unpacking, and starts it at the end.
    SETS_UP = 120.0
    # Waits between tries at deleting files Ollama (or antivirus) still has open.
    CLEANUP_DELAYS: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 60.0)
    # A registry that takes this long to name a model's files isn't going to. Ollama asks it
    # without a limit, so after the computer slept it can wait on a line that is long dead.
    SILENCE = 120.0
    QUIET = 15.0  # seconds without a new byte before the row says so

    def __init__(
        self,
        client_factory: Callable[[], Any],
        on_change: Callable[[], None] | None = None,
        *,
        ensure_ollama: Callable[[], str] | None = None,
        cannot_start: Callable[[], str] | None = None,
        retry_delays: tuple[float, ...] | None = None,
        load_check: Callable[[str, threading.Event], str | None] | None = None,
        plan: Callable[[str], pull_repair.Plan | None] | None = None,
        repair: Callable[[], Any] | None = None,
        split: Callable[[str], Any] | None = None,
        check: Callable[[str], str] | None = None,
        track: Callable[[str], Any] | None = None,
        on_ready: Callable[[str], None] | None = None,
        records: pull_records.Records | None = None,
    ) -> None:
        self._client_factory = client_factory
        self._on_change = on_change
        self._on_ready = on_ready
        self._ensure_ollama = ensure_ollama
        self._cannot_start = cannot_start or (lambda: "")
        # After a download: can Ollama actually start it? (None = yes, else why not.) It is
        # given the cancel event, because loading a big model can take longer than anyone waits.
        self._load_check = load_check
        self._plan = plan
        self._repair = repair
        self._split = split
        self._check = check
        self._track = track
        # All by `pull_key`, so that a model has one row and one download.
        self._tracked: dict[str, Any] = {}  # the files of a running download
        # Held while files are deleted, and while a new download looks at what is there.
        self._files = threading.Lock()
        self._delays = self.RETRY_DELAYS if retry_delays is None else tuple(retry_delays)
        self._lock = threading.Lock()
        self._pulls: dict[str, dict] = {}
        self._runs: dict[str, _Run] = {}
        self._looked = 0.0
        self._records = records or pull_records.Records()

    def _name(self, model: str) -> str:
        """What to download *model* by, however it was typed. ValueError says it is no model."""
        name = _own_name(clean_model_name(model))
        if not valid_model_name(name):
            raise ValueError(
                "That isn't a model name. Use one like qwen3:8b, or paste the address of "
                "the model's page on ollama.com or huggingface.co."
            )
        return name

    def start(self, model: str, label: str = "", anyway: bool = False) -> dict:
        return self._start(_Run(self._name(model), anyway), label)

    def _start(self, run: _Run, label: str) -> dict:
        with self._lock:
            current = self._pulls.get(run.key)
            if current and current["state"] == "running":
                running = self._runs[run.key]
                running.next_try = 0.0  # it may be waiting for its next try: now, then
                running.nudge.set()
                if self._row(run.key)["stalled"] >= self.QUIET and not running.finishing:
                    running.call.hang_up()  # or sit on a line that is dead: a new one, then
                return self._row(run.key)
            self._pulls[run.key] = self._entry(run.model, label)
            earlier = self._runs.get(run.key)
            if earlier is not None and not earlier.over:
                # Cancelled a moment ago and still winding down. If Ollama has installed the
                # model meanwhile, that was this download's doing, not the person's.
                run.had, run.client = earlier.had, earlier.client
            self._runs[run.key] = run
            row = self._row(run.key)
        run.thread = threading.Thread(
            target=self._work, args=(run,), name="cagentic-pull", daemon=True
        )
        run.thread.start()
        return row

    @staticmethod
    def _entry(model: str, label: str) -> dict:
        return {
            "model": model,
            "label": (label or model)[:200],
            "state": "running",
            "status": "Starting download…",
            "completed": 0,
            "total": 0,
            "error": "",
            "detail": "",
            "warning": "",
            "blocked": False,  # refused by `check`: can still be downloaded on purpose
            "can_retry": False,  # whether starting it again could end better
            "interrupted": False,  # it failed because Cagentic was closed
            "attempt": 1,
            "started": time.time(),
            "finished": 0.0,
        }

    def cancel(self, model: str) -> bool:
        # The entry lands in "cancelled" now rather than when the worker next hears from
        # Ollama, and the worker is told by hanging up on its call: a registry that says
        # nothing kept it, and the clearing up after it, waiting for ten minutes. The worker
        # can't overwrite a newer entry, because each run owns its event.
        key = pull_key(clean_model_name(model))
        with self._lock:
            run = self._runs.get(key)
            entry = self._pulls.get(key)
            if not run or not entry or entry["state"] != "running":
                return False
            run.far_off = self._far_off(run)
            run.stop()
            if run.installed:  # it is all here and stays: only the check afterwards is skipped
                entry.update(state="done", status="Ready to use", finished=time.time())
            else:
                entry.update(
                    state="cancelled", status="Cancelled", can_retry=True, finished=time.time()
                )
        self._records.end(key)
        return True

    def _far_off(self, run: _Run) -> bool:
        """Whether more is missing than can have come in unseen, before the connection is closed.

        Ollama says many times a second how far it is, so what two seconds bring is plenty.
        """
        row = self._row(run.key)
        missing, rate = row["total"] - row["completed"], row["rate"]
        if run.at == WAITING or not run.here:
            rate = 0
        return run.whole and rate is not None and missing > 2 * rate

    def over(self, model: str) -> bool:
        """Whether nothing is done for it any more; after a cancel, with its files removed, too."""
        with self._lock:
            run = self._runs.get(pull_key(clean_model_name(model)))
            return run is None or run.over

    def dismiss(self, model: str) -> None:
        key = pull_key(clean_model_name(model))
        with self._lock:
            entry = self._pulls.get(key)
            if not entry or entry["state"] == "running":
                return
            self._drop(key)
        self._records.end(key)

    def _drop(self, key: str) -> None:
        self._pulls.pop(key, None)
        self._runs.pop(key, None)

    def list(self) -> list[dict]:
        now = time.time()
        with self._lock:
            for key, entry in list(self._pulls.items()):
                if now - entry["finished"] > self.KEEP.get(entry["state"], math.inf):
                    self._drop(key)
            rows = [self._row(key) for key in self._pulls]
            open_ends = any(
                r["state"] == "done" and now - r["finished"] >= self.LOOK_EVERY or r["interrupted"]
                for r in rows
            ) or any(run.left_to for run in self._runs.values())
            look = open_ends and now - self._looked >= self.LOOK_EVERY
            if look:
                self._looked = now
        if look:
            # On its own thread: an Ollama that is slow to answer must not hold up the page.
            threading.Thread(target=self._compare, name="cagentic-pull-look", daemon=True).start()
        return in_order(rows)

    def _compare(self) -> None:
        """Hold the rows against what is installed.

        A model can be deleted after its download, here or in a terminal: not "ready" then. And
        one that Cagentic was closed on may have had every byte, so that Ollama installed it.
        And one that was cancelled here comes to an end elsewhere, which its row went on denying.
        """
        with self._lock:
            left = [key for key, run in self._runs.items() if run.left_to]
        # Before the list is asked for: the other one can be through with it in between.
        given_up = {key for key in left if not self._records.elsewhere(key)}
        asked = time.time()
        try:
            here = {pull_key(str(m["name"])) for m in self._client_factory().list_models_detailed()}
        except Exception:
            return  # nobody to ask, so nothing is known
        came, left_to = [], False
        with self._lock:
            for key, entry in list(self._pulls.items()):
                if entry["finished"] >= asked:
                    continue
                run = self._runs[key]
                if run.left_to and (key in here or key in given_up):
                    run.left_to = False
                    if key in here:
                        left_to = True
                        said = "Ready to use. Another Cagentic went on downloading it."
                        entry.update(state="done", status=said, can_retry=False)
                    else:
                        entry.update(status="Cancelled")
                    continue
                if entry["state"] == "done" and key not in here:
                    self._drop(key)
                elif entry["interrupted"] and key in here and not self._runs[key].had:
                    came.append(key)
                    entry.update(
                        state="done",
                        status="Ready to use",
                        error="",
                        can_retry=False,
                        interrupted=False,
                    )
        for key in came:
            self._records.end(key)
        if left_to:
            self._changed()

    def _row(self, key: str) -> dict:
        """The row as it is now: how fast, how long still, and what it is waiting for.

        Worked out when somebody looks. Written down when something happened, a row said
        "Downloading…" for as long as nothing did.
        """
        entry, run = self._pulls[key], self._runs[key]
        row: dict[str, Any] = {**entry, "rate": None, "eta": None, "stalled": 0, "waiting": False}
        # Installed, so it can be chosen, also while it is still being tried out.
        ready = entry["state"] == "done" or entry["state"] == "running" and run.installed
        row["usable"] = ready and not entry["warning"]
        # As in /api/models/loaded: "stopped" while it waits for Ollama, and why Cagentic can't
        # start that itself, or "".
        row["ollama"] = row["problem"] = ""
        if entry["state"] != "running" or run.at == BUSY:
            return row
        figures = run.meter.figures(row["completed"], row["total"] if run.whole else 0)
        row["stalled"] = silent = figures["stalled"] or 0
        if run.at == MOVING:
            row.update(rate=figures["rate"], eta=figures["eta"])
        row["waiting"] = run.problem is not None or silent >= self.QUIET
        if run.away_since and run.problem is not None:
            row.update(ollama="stopped", problem=run.missing)
        row["status"] = self._words(run, silent)
        return row

    def _words(self, run: _Run, silent: int) -> str:
        """The status of a download that needs the line."""
        goes_on = (
            "What has arrived is kept, and the download goes on as soon as it can."
            if run.here
            else "The download starts as soon as it can."
        )
        problem = run.problem
        if problem is not None and run.away_since:
            # Looked for every few seconds, so there is no counting down to the next look. And the
            # download begins by itself, so nobody is told to "try again".
            said = (run.missing or run.no_start or problem.text).replace(", then try again.", ".")
            if "isn't installed" in said and not run.here:
                goes_on = "The download starts by itself once it is."
            return f"{said} {goes_on}" if said.endswith(".") else f"{goes_on} {said}"
        if problem is not None:
            if run.failures > len(self._delays):  # not over in a minute: no more counting down
                return f"{problem.text} {goes_on}"
            left = run.next_try - time.monotonic()
            if run.at == WAITING and left > 0:
                # A clock that stands still between two looks, as on Windows, makes 60 seconds
                # 60.000000000001, and those are not 61.
                return f"{problem.text} Trying again in {math.ceil(left - 0.001) or 1}s…"
            return f"{problem.text} Trying again…"
        if silent >= self.QUIET:
            if run.at == LOOKING:
                return "The download server isn't answering. Still trying…"
            if silent >= 8 * self.QUIET:
                return f"No data is coming in. Check your internet connection. {goes_on}"
            return "No data is coming in. Still trying…"
        return "Looking up its files…" if run.at == LOOKING else "Downloading…"

    def active(self) -> bool:
        with self._lock:
            return any(e["state"] == "running" for e in self._pulls.values())

    def unfinished(self) -> Sequence[dict]:
        """Rows of the downloads that closing Cagentic now would end (see `stop`)."""
        with self._lock:
            keys = [key for key, run in self._runs.items() if self._half_done(run)]
            return in_order([self._row(key) for key in keys])

    def _half_done(self, run: _Run) -> bool:
        running = self._pulls[run.key]["state"] == "running" and not run.over
        return running and not run.finishing and not run.installed

    def _update(self, run: _Run, **changes: Any) -> None:
        with self._lock:
            entry = self._pulls.get(run.key)
            # Only the run that owns this entry may change it: after a cancel and
            # a quick new start, the old worker is still winding down.
            # A cancelled entry is already final, so it stays as the person left it.
            if entry is not None and self._runs.get(run.key) is run:
                if entry["state"] == "running":
                    entry.update(changes)

    def _blocked(self, run: _Run) -> bool:
        if self._check is None:
            return False
        self._update(run, status="Checking that Ollama can run it…")
        try:
            reason = self._check(run.model)
        except Exception:
            _log.warning("checking %s before its download failed", run.model, exc_info=True)
            return False
        if not reason:
            return False
        if self._was_installed(self._client_factory(), run.model):
            here = {"state": "done", "status": "Already on this computer", "warning": reason}
            self._update(run, **here, finished=time.time())
        else:
            self._update(
                run,
                state="error",
                status="Not downloaded",
                error=f"Not downloaded. {reason}",
                blocked=True,
                finished=time.time(),
            )
        return True

    def _work(self, run: _Run) -> None:
        try:
            if not run.anyway and self._blocked(run):
                return
            with self._files:  # so that a new start of it writes its record after this one
                if self._owns(run):
                    label = self._look_up(run).get("label") or run.model
                    self._records.begin(run.key, run.model, label)
                    if run.cancel.is_set() and not run.cut_off:
                        self._records.end(run.key)
            self._end(run, *self._download(run))
        finally:
            run.over = True

    def _look_up(self, run: _Run) -> dict:
        """The row of a run as it stands; nothing if a newer one has taken its place."""
        with self._lock:
            return dict(self._pulls.get(run.key) or {}) if self._runs.get(run.key) is run else {}

    def _download(self, run: _Run) -> tuple[str, PullProblem | None, str]:
        """Every connection it takes: (state, what went wrong, Ollama's own words for it)."""
        self._begin_tracking(run)
        repaired = False
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._attempt(run), None, ""
            except Exception as exc:  # the worker must always land in a final state
                if run.cancel.is_set():
                    return "cancelled", None, ""
                if run.up_to_date:
                    return "here", None, ""
                raw = str(exc) or exc.__class__.__name__
                away = exc.__class__.__name__ == "OllamaUnreachableError"
                # Magnitude's failures come with their meaning (`local_models.Downloads`).
                problem = getattr(exc, "problem", None) or pull_problem(raw, run.model)
            run.failures += 1
            if problem.passes == DAMAGED:  # both of Ollama's wordings name the right file first
                run.damaged.update(re.findall(r"sha256:[0-9a-f]{64}", raw)[:1] or [""])
            if run.failures <= len(self._delays) or not run.failures % 100:  # it may be days
                _log.warning("pull of %s failed (attempt %d): %s", run.model, attempt, raw)
            if self._repair is not None and not repaired and pull_repair.is_damaged_leftover(raw):
                repaired = True  # once: if it didn't help, more of it won't
                self._busy(run, "Clearing a damaged leftover…")
                try:
                    if self._repair():
                        continue
                except Exception:
                    _log.warning("clearing leftovers failed", exc_info=True)
            if not self._goes_on(run, problem):
                return "error", problem, raw[:600]
            self._update(run, attempt=attempt + 1, detail=raw[:600])
            run.away_since = (run.away_since or time.monotonic()) if away else 0.0
            if away and self._wake_ollama(run):
                continue
            pause = self._delays[min(run.failures, len(self._delays)) - 1] if self._delays else 1.0
            pause = min(pause, self.SOON) if away else pause
            run.problem, run.next_try, run.at = problem, time.monotonic() + pause, WAITING
            run.nudge.wait(pause)
            run.nudge.clear()
            if run.cancel.is_set():
                return "cancelled", None, ""

    def _goes_on(self, run: _Run, problem: PullProblem) -> bool:
        """Whether to wait and try again. To end here is to delete what has arrived."""
        more = run.failures <= len(self._delays)
        if problem.passes == DAMAGED:
            return max(run.damaged.values()) < 3
        if problem.passes == STAYS:
            # A model that is half here and suddenly "not found": the server's slip, most likely.
            return bool(run.here) and not problem.can_retry and more
        return problem.passes == WAIT or bool(run.here) or (problem.passes == PERHAPS and more)

    def _wake_ollama(self, run: _Run) -> bool:
        """Start an Ollama that doesn't answer; whether it does now.

        Not at once when it was here a moment ago: an old one started into its own update gets in
        the way of that, and so does a new one that is started while its setup is still at work.
        And once only, because somebody may have closed it on purpose.
        """
        try:
            run.missing = self._cannot_start()
        except Exception:
            _log.debug("couldn't look for Ollama", exc_info=True)
        if run.missing:
            run.left_alone = time.monotonic() + self.SETS_UP
            return False
        if self._ensure_ollama is None or run.woke_ollama:
            return False
        if run.had is not None:
            run.left_alone = max(run.left_alone, run.away_since + self.COMES_BACK)
        if time.monotonic() < run.left_alone:
            return False
        run.woke_ollama = True
        self._busy(run, "Starting Ollama…")
        try:
            run.no_start = self._ensure_ollama()
        except Exception:
            _log.debug("starting Ollama for a download failed", exc_info=True)
            return False
        return not run.no_start

    def _busy(self, run: _Run, status: str) -> None:
        run.at = BUSY
        self._update(run, status=status)

    def _end(self, run: _Run, state: str, problem: PullProblem | None, detail: str) -> None:
        """What is left to do once Ollama is done, or was stopped, and what the row says then."""
        if state == "here":
            with self._files:
                if self._owns(run):
                    self._forget(run)
                    self._records.end(run.key)
            self._changed()  # whoever asked for it didn't know
            said = "Ready to use" if run.resumed else "Already on this computer"
            self._update(run, state="done", status=said, detail="", finished=time.time())
            return
        if run.cut_off:
            self._leave(run)
            return
        if state == "done":
            with self._lock:
                run.installed = not run.cancel.is_set()
            if run.installed:
                self._ready(run)
            else:
                self._take_back(run)
            return
        # The reason comes first and the clearing up after it, which can take a while.
        self._update(
            run,
            state=state,
            status="Cancelled" if problem is None else "Download failed",
            error=problem.text if problem else "",
            detail=detail,
            can_retry=problem is None or problem.can_retry,
            finished=time.time(),
        )
        self._keep_failure(run)
        self._clear(run, problem)
        self._keep_failure(run)

    def _keep_failure(self, run: _Run) -> None:
        """A reason that nobody may have read yet is still there after a restart.

        One that came within a minute of the click has been read.
        """
        row = self._look_up(run)
        if row.get("state") == "error":
            if row["finished"] - row["started"] > 60:
                self._records.failed(run.key, row)
            else:
                self._records.end(run.key)

    def _ready(self, run: _Run) -> None:
        with self._files:
            if self._owns(run):
                self._forget(run)
                self._records.end(run.key)
        self._changed()
        warning = ""
        if self._load_check is not None:
            # Mete, Dec 2026: a Hugging Face model downloaded fine, then every chat
            # failed with "unknown projector type". Better to say so here, where
            # deleting it is one click, than in the first reply.
            self._busy(run, "Downloaded. Making sure it runs…")
            try:
                warning = self._load_check(run.model, run.cancel) or ""
            except Exception:
                _log.debug("load check after pull failed", exc_info=True)
        if self._on_ready is not None and not warning and not run.cancel.is_set():
            try:
                self._on_ready(run.model)
            except Exception:
                _log.warning("%s is ready, but nobody could be told", run.model, exc_info=True)
        self._update(
            run,
            state="done",
            status=f"Downloaded, but {self.ENGINE} can't run it" if warning else "Ready to use",
            warning=warning,
            detail="",  # of a wait it got over
            finished=time.time(),
        )

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                _log.debug("model list refresh after pull failed", exc_info=True)

    # -- leaving nothing behind --

    def _clear(self, run: _Run, problem: PullProblem | None) -> None:
        """Delete what a stopped download brought in, however long Ollama holds on to it."""
        error, cancelled = problem.text if problem else "", problem is None
        tracked = self._tracked.get(run.key)
        if cancelled and run.here:
            self._say(run, "Cancelled. Removing what had arrived…")
        for delay in (*self.CLEANUP_DELAYS, None):
            gone = self._discard(run)
            if gone is not False:
                break
            if delay is None:
                with self._files:
                    if self._owns(run):
                        self._tracked.pop(run.key, None)  # its notes stay: see clear_interrupted
                break
            if error:
                self._say(run, error=f"{error} What had arrived is still being removed.")
            time.sleep(delay)
        if gone is False:
            if cancelled:
                self._say(
                    run, "Cancelled. Some files are still in use, so Cagentic removes them later."
                )
            return
        self._say(run, completed=0)
        if problem:
            if problem is DISK_FULL and tracked is not None:
                error = self._shortage(run, tracked) or error
            if run.removed:
                again = ", so a retry starts over" if problem.can_retry else ""
                error = f"{error} What had arrived was removed{again}."
            self._say(run, error=error)
        elif run.had is False and self._was_installed(run.client, run.model):
            # The last byte and the Cancel crossed, and Ollama went on to install it. Unless too
            # much was missing for that: then `ollama pull` in a terminal fetched the rest, and
            # the model that it had just called a "success" was deleted here.
            self._take_back(run)
        elif self._records.elsewhere(run.key):
            other = "Another Cagentic, such as one in a terminal, is still downloading it."
            run.left_to = True
            self._say(run, f"Cancelled here. {other}")
        elif run.here and getattr(tracked, "out_of_reach", False):
            self._say(run, OUT_OF_REACH)
        else:
            self._say(run, "Cancelled. Nothing was kept." if gone else "Cancelled")

    def _shortage(self, run: _Run, tracked: Any) -> str:
        """How much is missing on a disk that something else filled half way; "" if unknown."""
        made_of = run.plan or run.parts
        room = tracked.room(made_of.files) if made_of else None
        if room is None:
            return ""
        needed, free, folder = room
        needed += run.parts.extra if run.parts else 0
        if needed <= free:
            return ""
        return pull_problem(pull_repair.no_room(needed, free, folder)).text

    def _take_back(self, run: _Run) -> None:
        """Ollama had every byte when Cancel was pressed, and installed the model regardless."""
        for delay in (*self.CLEANUP_DELAYS, None):
            with self._files:  # held, so that a new download of it waits and starts clean
                if not self._owns(run):
                    return  # wanted again
                shared = run.shared or run.far_off or self._records.elsewhere(run.key)
                if run.had is not False or shared:
                    # An update of a model that was here before: that one isn't half of anything.
                    # And one that somebody else was asked for as well isn't ours to delete.
                    self._forget(run)
                    said = "Ready to use. It had already finished when you cancelled."
                    if run.had is False and run.far_off:
                        said = "Ready to use. Another program went on downloading it."
                    self._say(run, said, state="done", can_retry=False)
                    break
                try:
                    # Where it was installed. The settings can name another computer by now, and
                    # the model of that name there has nothing to do with this download.
                    run.client.delete_model(run.model)
                except Exception:
                    _log.warning("deleting the cancelled %s failed", run.model, exc_info=True)
                    if delay is None:
                        said = "Cancelled too late: it is installed. Delete it under Installed."
                        self._say(run, said)
                        break
                else:
                    self._forget(run)
                    self._say(run, "Cancelled. Nothing was kept.")
                    return
            time.sleep(delay)
        self._changed()

    def _forget(self, run: _Run) -> None:
        """The files belong to an installed model now, or are gone with it."""
        tracked = self._tracked.pop(run.key, None)
        if tracked is None:
            return
        try:
            tracked.finished()
        except Exception:  # its disk may be full now. The next start finds out whose they are.
            _log.warning("could not clear the notes of %s", run.model, exc_info=True)

    def _owns(self, run: _Run) -> bool:
        with self._lock:
            return self._runs.get(run.key, run) is run

    def _say(self, run: _Run, status: str = "", **changes: Any) -> None:
        """Change a row that is over already, unless a newer download of the model has it."""
        with self._lock:
            entry = self._pulls.get(run.key)
            if entry is not None and self._runs.get(run.key) is run:
                entry.update(changes, status=status or entry["status"])

    def _begin_tracking(self, run: _Run) -> None:
        if self._track is None:
            return
        try:
            with self._files:
                if self._owns(run):
                    self._tracked[run.key] = self._track(run.model)
        except Exception:
            _log.warning("can't note the files of %s", run.model, exc_info=True)

    def _discard(self, run: _Run) -> bool | None:
        """Delete what a stopped download brought in; False if some of it is still there.

        None when there was nothing to delete, or no way to (an Ollama on another computer).
        """
        tracked = self._tracked.get(run.key)
        if tracked is None or not self._owns(run):
            return None  # nothing noted, or a newer download of it took the files over
        if self._records.elsewhere(run.key):
            # Ollama has one set of files for both, so they and their notes are that one's now.
            with self._files:
                if self._owns(run):
                    self._tracked.pop(run.key, None)
            return None
        tracked.settle()  # takes seconds, so nobody else is made to wait for it
        with self._files:
            if not self._owns(run):
                return None
            others = [t for key, t in list(self._tracked.items()) if key != run.key]
            try:
                gone = tracked.remove(lambda digest: any(digest in t.seen for t in others))
            except Exception:
                _log.warning("clearing the download of %s failed", run.model, exc_info=True)
                gone = False
            run.removed = run.removed or tracked.removed
            if gone:
                self._tracked.pop(run.key, None)
            return gone if tracked.touched or not gone else None

    # -- closing, and the next start --

    def stop(self, seconds: float = 8.0) -> None:
        """Cagentic is closing: end what runs, and delete what has arrived, as after a Cancel.

        Nobody pressed Cancel, though, so the next start says what didn't finish (`recall`). What
        can't be deleted within *seconds* is deleted then. A model whose every byte is here is
        left to Ollama, which installs it without us.
        """
        with self._lock:
            runs = [run for run in self._runs.values() if not run.over]
            for run in runs:
                if self._half_done(run):
                    run.cut_off = True
                    run.stop()
        end = time.monotonic() + seconds
        for run in runs:
            if run.thread is not None and not run.finishing:
                run.thread.join(max(0.0, end - time.monotonic()))

    def _leave(self, run: _Run) -> None:
        for delay in (0.5, 1.0, 2.0, 4.0, None):
            gone = self._discard(run)
            if gone is not False:
                self._records.add(run.key, removed=run.removed)
                return
            if delay is not None:
                time.sleep(delay)

    def recall(self) -> None:
        """Rows for what an earlier run of Cagentic left: cut off by its end, or failed in it."""
        for record in self._records.left():
            model = str(record["model"])
            run = _Run(model, anyway=False)
            run.over, run.had = True, bool(record.get("had"))
            entry = self._entry(model, str(record.get("label") or ""))
            if record.get("row"):
                entry.update({k: v for k, v in record["row"].items() if k in entry})
            else:
                what = "This update" if run.had else "This download"
                entry.update(
                    state="error",
                    status="Didn't finish",
                    error=f"{what} didn't finish, because {record.get('closes')} was closed.",
                    can_retry=True,
                    interrupted=True,
                    started=float(record.get("started") or time.time()),
                    finished=time.time(),
                )
                if record.get("removed"):
                    entry["error"] += " What had arrived was removed, so a retry starts over."
                elif pull_cleanup.is_noted(model) and not self._records.elsewhere(run.key):
                    entry["error"] += " What had arrived is being removed."
            with self._lock:
                if run.key in self._pulls:
                    continue  # started again already
                self._pulls[run.key], self._runs[run.key] = entry, run
            self._records.failed(run.key, entry)

    def clear_interrupted(self) -> int:
        """Clear what downloads cut off by a quit or a power cut left on the disk."""
        cleared = 0
        for model in pull_cleanup.noted():
            key = pull_key(model)
            if key in self._tracked or self._records.elsewhere(key):
                continue
            left = pull_cleanup.Unfinished(None, model)
            if left.whole() and self._see_through(key):
                continue
            left.settle()  # takes seconds, so a new download of it isn't made to wait for that
            with self._files:
                if key in self._tracked:
                    continue
                others = list(self._tracked.values())
                gone = left.remove(lambda digest: any(digest in t.seen for t in others))
            cleared += gone
            self._cleared(key, gone)
        return cleared

    def _see_through(self, key: str) -> bool:
        """Finish a download that Cagentic was closed on with every byte here.

        Ollama was checking the files, and may be at it still. Deleted under its hands, the model
        would be lost for a restart that took two seconds.
        """
        with self._lock:
            entry = self._pulls.get(key)
            if not entry or not entry["interrupted"]:
                return False  # one that was cancelled, and couldn't be cleared then
        run = _Run(entry["model"], anyway=True)
        run.resumed = True
        self._start(run, entry["label"])
        return True

    def _cleared(self, key: str, gone: bool) -> None:
        with self._lock:
            entry = self._pulls.get(key)
            if not gone or not entry or not entry["interrupted"] or entry["state"] != "error":
                return
            entry["error"] = entry["error"].replace(
                "What had arrived is being removed.",
                "What had arrived was removed, so a retry starts over.",
            )
            row = dict(entry)
        self._records.failed(key, row)

    def _expect(self, run: _Run, client: Any, files: dict[str, int]) -> None:
        """Note every file of the download before it begins. The total is right from the start
        then, and nothing that it brings in goes unnoticed."""
        have = {f for f in files if f.startswith("sha256:") and client.has_blob(f)}
        tracked = self._tracked.get(run.key)
        if tracked is not None:
            tracked.saw(*files)
        run.whole, run.before = True, have
        for digest, size in files.items():
            run.layers[digest] = (size if digest in have else 0, size)
        self._update(run, **run.progress())

    def _look_ahead(self, run: _Run, client: Any) -> None:
        """Learn every file of the download before it begins; raises when they can't fit."""
        # Ollama has to be up: only it knows which files are here, and where.
        if self._plan is None or run.plan is not None or run.had is None:
            return
        plan = self._plan(run.model)
        if plan is None:
            return
        tracked, room = self._tracked.get(run.key), None
        try:
            self._expect(run, client, plan.files)
            if tracked is not None:
                room = tracked.room(plan.files)
        except Exception:
            _log.warning("could not look ahead at %s", run.model, exc_info=True)
            return
        run.plan = plan
        if room is not None:
            needed, free, folder = room
            taken = min(free, self._promised(run))
            if needed > free - taken:
                raise RuntimeError(pull_repair.no_room(needed, free, folder, taken))

    def _in_parts(self, run: _Run) -> Any:
        """The files of a model that Ollama can't pull by itself; None for any other."""
        if run.parts is None and self._split is not None:
            try:
                run.parts = self._split(run.model) or False
            except HubError as exc:
                # Hugging Face can't be asked, so it stays open. Ollama may be able to pull it all
                # the same, and if not, its error is the one to explain.
                _log.warning("could not look up the files of %s: %s", run.model, exc)
        return run.parts or None

    def _promised(self, run: _Run) -> int:
        """Bytes the other running downloads are still going to write."""
        with self._lock:
            others = [
                (self._runs[key], entry["total"] - entry["completed"])
                for key, entry in self._pulls.items()
                if entry["state"] == "running" and key != run.key
            ]
        promised = 0
        for other, left in others:
            tracked, plan = self._tracked.get(other.key), other.plan
            # On a drive without sparse files (exFAT) all of a download's room is taken from its
            # first byte on, and what is still to come has gone from the free space already.
            room = tracked.room(plan.files) if tracked is not None and plan is not None else None
            promised += max(0, left) if room is None else room[0]
            promised += other.parts.extra if other.parts else 0
        return promised

    def _was_installed(self, client: Any, model: str) -> bool | None:
        try:
            names = {pull_key(str(m.get("name"))) for m in client.list_models_detailed()}
        except Exception:
            _log.debug("couldn't ask whether %s is installed", model, exc_info=True)
            return None
        return pull_key(model) in names

    def _attempt(self, run: _Run) -> str:
        """One connection to Ollama: "done", "cancelled" or "here" already, or an exception."""
        with self._lock:
            if run.cancel.is_set():
                return "cancelled"
            run.call = call = hang_up.Call()
            run.finishing = False  # it was, and one of the files turned out to be damaged
        run.meter.fresh()
        if run.at == BUSY:  # with Ollama, for half a minute while that was loading a model
            run.meter.begin()
        run.at = LOOKING
        # Nobody but the registry ends this wait, and it may be waiting on a dead line itself.
        silence = threading.Timer(self.SILENCE, call.hang_up)
        silence.daemon = True
        try:
            with hang_up.on(call):
                client = self._client_factory()
                if run.client is not None and _host_of(run.client) != _host_of(client):
                    run.had = None  # what another Ollama had says nothing about this one
                run.client = client
                return self._pull(run, client, silence)
        except Exception as exc:
            if call.ended and not run.cancel.is_set():
                raise _Silence("the download server didn't say what the model is made of") from exc
            raise
        finally:
            silence.cancel()

    def _pull(self, run: _Run, client: Any, silence: threading.Timer) -> str:
        model, cancel = run.model, run.cancel
        if run.had is None:
            run.had = self._was_installed(client, model)
            if run.had:
                self._records.add(run.key, had=True)
        parts, stream = self._in_parts(run), None
        run.shared = run.shared or self._records.elsewhere(run.key)
        if parts is not None and self._records.elsewhere(run.key, sooner=True):
            # Ollama lets two of its clients share a download. Two of us would write one file.
            raise _Elsewhere("another Cagentic is downloading it")
        if parts is None:
            self._look_ahead(run, client)
        elif not run.whole:
            self._expect(run, client, parts.files)
        if run.had and not run.failures and (parts is not None or self._plan is not None):
            if parts is None and run.plan is None:
                return "here"  # its registry says nothing, so neither would Ollama
            run.up_to_date = run.before >= set(run.layers)
        if run.plan is not None:
            pull_repair.hand_over_small_files(client, run.plan, cancel)
        began: dict[str, int] = {}  # file -> how much of it was here when this one began
        try:
            if cancel.is_set():
                return "cancelled"
            if parts is None:
                stream = client.pull_stream(model)
            else:
                stream = parts.download(client, cancel, self._promised(run))
            silence.start()
            for event in stream:
                if run.away_since:  # Ollama is there now, whatever its registry says
                    run.away_since, run.problem = 0.0, None
                status = str(event.get("status") or "")
                if status.startswith(("verifying", "writing", "removing")):
                    run.finishing = True
                if cancel.is_set():
                    if not run.finishing:
                        return "cancelled"
                    # Hanging up doesn't stop Ollama any more: it goes on to install the model.
                    # So see it through, and delete the model then (`_take_back`).
                    self._say(run, "Cancelled. Removing it once Ollama has checked the files…")
                if event.get("error"):
                    said = str(event["error"])
                    if run.parts is None and self._split is not None and "sharded" in said.lower():
                        raise _Unlisted(said)
                    raise RuntimeError(said)
                digest = event.get("digest")
                tracked = self._tracked.get(run.key)
                if tracked is not None:
                    tracked.saw(str(digest or event.get("stored") or ""))
                if status == "success":
                    self._update(run, **run.all_here())
                    # Asked for all the same: its name may stand for something newer now, made of
                    # files that are here under another name.
                    return "here" if run.up_to_date else "done"
                if digest and event.get("total"):
                    silence.cancel()
                    done, size = int(event.get("completed") or 0), int(event["total"])
                    if run.count(str(digest), done, size, began) and run.problem is not None:
                        run.problem, run.failures = None, 0  # it goes on
                        self._update(run, detail="")
                    self._moving(run)
                elif not status.startswith("pulling"):
                    silence.cancel()
                    run.problem = None
                    self._update(run, **(run.all_here() if run.layers else {}))
                    self._busy(run, _friendly_status(status))
            if cancel.is_set():
                return "cancelled"
            # The stream ending is not success: Ollama closing early (it was
            # restarted, or crashed) used to be reported as "Ready to use" for a
            # model that wasn't there.
            raise _Interrupted("Ollama closed the download before it finished")
        finally:
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:
                    pass

    def _moving(self, run: _Run) -> None:
        so_far = run.progress()
        if run.whole and so_far["completed"] >= so_far["total"]:
            # "99%", or "100%" and "Downloading…", for as long as Ollama checked 36 GB.
            self._busy(run, "Downloaded. Checking the files…")
        else:
            run.at = MOVING
        self._update(run, **so_far)


class _UntilNeeded:
    """The cancel of a check that also ends it when somebody needs the memory it takes.

    A *first* model is what the person waits for, so it is tried out for a moment only: what can't
    run says so at once or nearly, and a big one that can was read from the disk twice.
    """

    LOOK_EVERY = 0.5
    MOMENT = 8.0

    def __init__(
        self, cancel: threading.Event, unused: Callable[[], bool], first: bool = False
    ) -> None:
        self._cancel, self._unused, self._first = cancel, unused, first
        self._began = self._looked = self._clock()

    def _clock(self) -> float:
        return time.monotonic()

    def is_set(self) -> bool:
        now = self._clock()
        if self._cancel.is_set() or self._first and now - self._began > self.MOMENT:
            return True
        if now - self._looked < self.LOOK_EVERY:
            return False
        self._looked = now
        return not self._unused()


def ollama_downloads(
    client: Callable[[], Any],
    *,
    on_change: Callable[[], None] | None = None,
    on_ready: Callable[[str], None] | None = None,
    ensure_ollama: Callable[[], str] | None = None,
    unused: Callable[[str], bool] | None = None,
    first: Callable[[], bool] = lambda: False,
    closes: str = "its terminal",
) -> PullManager:
    """The downloads of the Ollama that *client* returns, with all the help they get.

    In one place, because the app, its first-run screen and the terminal each put this
    together for themselves, and each lacked something the others had learned.

    `unused(model)` says whether nothing but *model* is in memory, and nobody waits for one. A
    model is only loaded to see that it runs while that holds, and for a moment only when it is the
    `first()` one, which somebody is waiting for.
    *closes* is what somebody closed when a download didn't finish because of that.
    """
    from . import model_memory, ollama_support, split_models  # the last two import this module

    def repair() -> int:
        ollama = client()
        return pull_repair.clear_damaged_leftovers(ollama.host, folder=ollama.models_folder())

    def nothing_else_loaded(name: str) -> bool:
        return all(pull_key(str(m.get("name"))) == pull_key(name) for m in client().loaded_models())

    def runs(name: str, cancel: threading.Event) -> str | None:
        """Why Ollama can't run what it has just downloaded; None when it can, or may."""
        ollama, free = client(), unused or nothing_else_loaded
        problem: str | None = ollama_support.why_not(ollama, ollama.architecture(name))
        # Ollama's own library holds what Ollama runs. A file from Hugging Face can hold anything,
        # and only loading it shows that. But Ollama makes room by unloading, so a download in the
        # background cost people the model they were chatting with. When something is in memory the
        # question stays open: whoever chooses the model has it loaded, and is told then.
        if not problem and pull_key(name).startswith("hf.co/") and free(""):
            problem = ollama.load_check(name, _UntilNeeded(cancel, lambda: free(name), first()))
            if problem == "":
                ollama_support.remember_failure(ollama, name, None)
        if problem:
            ollama_support.remember_failure(ollama, name, problem)
        return problem or None

    return PullManager(
        client,
        on_change,
        on_ready=on_ready,
        ensure_ollama=ensure_ollama,
        cannot_start=lambda: model_memory._cannot_start(client().host),
        load_check=runs,
        # Also what an earlier download of it came to. Nobody should wait for that one twice.
        check=lambda name: ollama_support.installed_problem(client(), name, architecture(name)),
        plan=pull_repair.plan,
        repair=repair,
        track=lambda name: pull_cleanup.Unfinished(client(), name),
        split=split_models.find,
        records=pull_records.Records(closes),
    )


def _friendly_status(status: str) -> str:
    """What Ollama (or `split_models`) is doing once it needs no line any more."""
    s = status.lower()
    if s.startswith("verifying"):
        return "Downloaded. Checking the files…"
    if s.startswith("writing manifest") or s.startswith("removing"):
        return "Downloaded. Finishing up…"
    if s.startswith("adding"):
        return f"Downloaded. {status}"
    return status[:1].upper() + status[1:] if status else "Working…"


def _has(m: str, *needles: str) -> bool:
    return any(n in m for n in needles)


def _code(m: str, *codes: int) -> bool:
    # Whole numbers only: a blob digest ("sha256-9f403b…") once read as a 403
    # and was reported as a gated repository.
    return any(re.search(rf"(?<![\w-]){c}(?![\w-])", m) for c in codes)


def _server_error(m: str) -> bool:
    """A 5xx from the download server, whatever its number (Cloudflare has its own 52x)."""
    return bool(re.search(r"(?:^|: |http |status |status code )5\d\d(?![\w-])", m))


DISK_FULL = PullProblem(
    "There isn't enough disk space for this model. Free some space or delete a model you no "
    "longer use, then try again."
)


def pull_problem(message: str, model: str = "") -> PullProblem:
    """What a pull error means for the person, and for the download.

    The texts matched are Ollama's own (its registry client, Hugging Face's
    answers relayed through it, Go's network errors on Windows and Unix) and
    the client's connection messages. The order matters: the specific ones come
    first, because a network error often quotes an address or a status that a
    later rule would misread.

    Nothing raw gets through. An error nobody has met yet is called that, and is
    retried: it used to be shown as it came and given up on at once, which turned
    every new wording of a passing fault into a dead end.
    """
    said = PullProblem
    m = (message or "").lower()
    hub = _has(f"{model} {message}".lower(), "hf.co", "huggingface")
    # -- this computer --
    room = re.search(
        r"not enough space: (\d+) bytes needed in (.*), (\d+) bytes free(?:, (\d+) bytes taken)?",
        message or "",
    )
    if room:
        drive = re.match(r"([A-Za-z]:)", room[2])
        where = f"drive {drive[1].upper()}" if drive else "the drive Ollama saves models on"
        free = f"{fmt_bytes(int(room[3]))} free"
        if room[4]:
            free += f", but {fmt_bytes(int(room[4]))} of that is for downloads already running"
        return said(
            f"This download needs {fmt_bytes(int(room[1]))} of disk space, and {where} has "
            f"{free}. Free some space or delete a model you no longer use, then try again.",
        )
    if _has(m, "no space left", "not enough space", "disk full", "disk quota", "insufficient"):
        return DISK_FULL
    if _has(m, "file too large", "file size exceeds", "file size limit"):
        return said(
            "The drive Ollama saves models on can't hold a file this big. That is usual for "
            "FAT32 drives: move Ollama's models folder to another drive.",
        )
    if _has(
        m,
        "input/output error",
        "i/o device error",
        "cyclic redundancy",
        "corrupted and unreadable",
    ):
        return said(
            "The drive Ollama saves models on reported a read or write error. Check the "
            "drive, or move Ollama's models folder to another one.",
        )
    # A firewall refuses with the same words: "dial tcp …: connect: permission denied".
    if "dial tcp" not in m and _has(
        m,
        "cannot find the path",
        "cannot find the file",
        "cannot find the drive",
        "device is not ready",
        "no such file or directory",
        "read-only file system",
        "permission denied",
        "operation not permitted",
    ):
        return said(
            "Ollama can't write to its models folder. Check in Ollama's settings that the "
            "folder exists, that its drive is connected, and that you may write there.",
        )
    if _has(m, "being used by another process", "access is denied", "sharing violation"):
        return said(
            "Another program had the model file open (often antivirus scanning it).",
            PERHAPS,
        )
    if _has(m, "invalid character '\\x00'") or m.strip() == "eof":
        return said(
            "A leftover from an earlier download is damaged, and Ollama trips over it. Delete "
            "the files with “-partial” in their name from the “blobs” folder inside Ollama's "
            "models folder, then try again.",
        )
    # -- the network --
    if _has(m, "x509", "certificate", "unknown authority"):
        return said(
            "Ollama couldn't verify the download server's certificate. A VPN, proxy or "
            "antivirus that inspects HTTPS usually causes this: let Ollama through it.",
            IN_THE_WAY,
        )
    if _has(m, "proxyconnect", "proxy authentication") or _code(m, 407):
        return said(
            "Ollama couldn't get through this computer's proxy. Check the proxy address and "
            "sign-in, then restart Ollama.",
            IN_THE_WAY,
        )
    if _has(
        m,
        "looking for beginning of value",
        "unexpected end of json",
        "gave http response to https client",
        "came instead of the file",
    ):
        return said(
            "Something on this network answered instead of the download server, such as a "
            "Wi-Fi sign-in page, a VPN or a web filter. Open any website to check.",
            WAIT,
        )
    # Hugging Face's own 401 names huggingface.co while Ollama asked hf.co. That is how a
    # gated or missing repo really arrives (seen on Mete-PC, Dec 2026), not a bad network.
    if _has(m, "redirect target not allowed", "blocked redirect") or re.search(
        r'realm host "(?!huggingface\.co"|hf\.co")[^"]', m
    ):
        return said(
            "This network sent Ollama to an address it doesn't trust. A VPN or a DNS filter "
            "usually causes this: turn it off for the download.",
            WAIT,
        )
    if _has(
        m,
        "dial tcp",
        "no such host",
        "getaddrinfo",
        "network is unreachable",
        "no route to host",
        "temporary failure in name resolution",
        "lookup ",
    ):
        return said(
            "Ollama can't reach the download server. Check your internet connection, and any "
            "firewall or VPN.",
            WAIT,
        )
    if _has(m, "nothing is listening", "connection refused", "actively refused", "10061"):
        return said("Ollama isn't running. If it doesn't start by itself, open it.", WAIT)
    # -- the model --
    if _has(
        m,
        "newer version of ollama",
        "requires a newer version",
        "update ollama",
        "requires ollama version",
    ):
        return said(
            "This model needs a newer Ollama than the one installed. "
            "Update Ollama from ollama.com/download, then download it again.",
        )
    if _has(m, "split model is gated"):
        return said(
            "This model is gated or private on Hugging Face and comes in several files. "
            "Cagentic can only download those from open repositories.",
            IN_THE_WAY,
            can_retry=False,
        )
    if _has(m, "files of this model changed"):
        return said(
            "This model was changed on Hugging Face after the download began. Start it again to "
            "get it as it is now."
        )
    if _has(m, "sharded", "split gguf", "split across"):
        return said(
            "This model comes in several files, and Cagentic couldn't tell which ones belong "
            "together. Open its page under Models and pick a size from the list.",
            can_retry=False,
        )
    if _has(m, "not a valid quantization", "invalid quantization", "quantization scheme"):
        return said(
            "That size isn't in this repository. Pick another one from the list.",
            can_retry=False,
        )
    if _has(m, "not gguf", "compatible with llama.cpp", "no gguf"):
        return said("This repository has no GGUF file Ollama can use.", can_retry=False)
    if _has(m, "mlx support", "mlx runtime", "no compatible manifest"):
        return said(
            "There is no version of this model that Ollama can run on this computer. "
            "Pick another size or another model.",
            can_retry=False,
        )
    if _has(m, "no location header"):
        return said(
            "Ollama couldn't fetch one of this model's files, because the server sent it in a "
            "way Ollama doesn't accept.",
            PERHAPS,
        )
    if _has(
        m, "gated", "unauthorized", "access to model", "authentication required", "realm host"
    ) or _code(m, 401, 403):
        if hub:
            return said(
                "Hugging Face won't hand over this model: it is gated, private or no longer "
                "there. If its page asks you to accept a licence, accept it, add your Ollama "
                "key at huggingface.co/settings/keys, then try again.",
                IN_THE_WAY,
            )
        return said(
            "The download server refused access to this model. It may be private or gated, or "
            "a VPN or firewall is in the way.",
            IN_THE_WAY,
        )
    if _code(m, 451):
        return said("This model isn't available where you are.", IN_THE_WAY, can_retry=False)
    if _has(m, "invalid model name", "invalid reference", "invalid model path", "unqualified"):
        return said("Ollama doesn't accept that model name.", can_retry=False)
    if m.strip() == "file does not exist":  # an unknown model is "pull model manifest: file …"
        return said(
            "The download server lists this model, but one of its files is missing there. Pick "
            "another size, or the same model from someone else.",
            can_retry=False,
        )
    if _has(m, "file does not exist", "manifest unknown", "not found", "no such model") or _code(
        m, 404
    ):
        return said(
            "That model or size wasn't found. Check the name, or pick one from the list.",
            can_retry=False,
        )
    # -- usually passes --
    if _has(m, "digest mismatch", "size mismatch", "checksum"):
        return said("A downloaded piece was damaged.", DAMAGED)
    if _has(m, "too many requests", "rate limit") or _code(m, 429):
        return said("The download server is limiting downloads right now.", WAIT)
    if _server_error(m) or _has(m, "service unavailable", "bad gateway", "internal server error"):
        return said("The download server is having problems.", WAIT)
    if _has(m, "closed the download"):
        return said("Ollama closed or restarted during the download.", PERHAPS)
    if _has(m, "didn't say what the model is made of"):
        return said("The download server isn't answering.", WAIT)
    if _has(m, "stopped responding", "didn't answer in time"):
        return said("Ollama stopped answering.", PERHAPS)
    if _has(
        m,
        "max retries exceeded",
        "eof",
        "connection reset",
        "forcibly closed",
        "established connection",
        "wsarecv",
        "wsasend",
        "broken pipe",
        "timeout",
        "timed out",
        "deadline exceeded",
        "stalled",
        "too slow",
        "connection aborted",
        "connection broken",
        "closed network connection",
        "context canceled",
        "http2",
        "stream error",
        "goaway",
        "tls:",
        "tls handshake",
        "temporar",
    ) or _code(m, 408):
        return said("The connection to the download server dropped.", WAIT)
    return said("The download stopped, and Ollama gave a reason Cagentic doesn't know.", PERHAPS)


def explain_pull_error(message: str, model: str = "") -> tuple[str, bool]:
    """(what to tell the person, whether trying again can help by itself)."""
    problem = pull_problem(message, model)
    return problem.text, problem.passes in (WAIT, PERHAPS, DAMAGED)
