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
import os
import re
import threading
import time
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from functools import cache
from itertools import islice
from typing import Any, Callable
from urllib.parse import parse_qsl, quote, unquote

import requests

from . import hardware, pull_cleanup, pull_repair
from .fmt import fmt_bytes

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

_QUANT_TOKEN_RX = re.compile(
    r"^(?:(?:I|P?T|P)?Q\d(?:_[A-Z0-9]+)*|BF16|FP?16|F32|FP8|MXFP[48](?:_MOE)?|NVFP4(?:_MOE)?"
    r"|ROCMFP[A-Z0-9_]+)$",
    re.IGNORECASE,
)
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


def valid_repo(repo: str) -> bool:
    return bool(_REPO_RX.match(repo or "")) and ".." not in repo


def valid_model_name(name: str) -> bool:
    return bool(_MODEL_RX.match(name or "")) and ".." not in name


# What is around a name in a chat, a post or a terminal.
_AROUND_RX = re.compile(r"""^[`"'“”‘’(<\[]+|[`"'“”‘’)>\],;.!?]+$""")
_HUB_PAGE_RX = re.compile(
    r"(?:hf://|(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)(?=[/?#]|$)/?)([^?#]*)\??([^#]*)",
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


def _hf_ask(url: str, params: Any = None) -> requests.Response:
    from . import __version__

    try:
        r = requests.get(
            url,
            params=params,
            timeout=_HF_TIMEOUT,
            headers={"User-Agent": f"cagentic/{__version__}", "Accept": "application/json"},
        )
    except requests.RequestException as exc:
        raise HubError(
            "Hugging Face could not be reached. Check your internet connection."
        ) from exc
    if r.status_code == 404:
        raise HubError("That repository was not found on Hugging Face.")
    if r.status_code == 429:
        raise HubError("Hugging Face is rate limiting requests. Try again in a minute.")
    if r.status_code in (401, 403):
        raise HubError("That repository is private or gated on Hugging Face.")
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
    *("author", "downloads", "likes", "gated", "lastModified", "pipeline_tag", "tags", "gguf"),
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
    **dict.fromkeys(("diffusion", "comfyui", "image", "video", "vae", "sdxl", "sd3"), "pictures"),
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
        # Where it read an adapter, a model beside it has a quantization in its name.
        if kind and not writes and not side:
            parts = _PART_WORDS.difference(name, ("mtp", "fastmtp"))
            if not any(
                (quant_of(f) or _SHARD_RX.search(f)) and not parts.intersection(_words(f))
                for f in whole
            ):
                return likely or "part"
    if talks or purpose or writes:
        return ""
    if side or kind in _HELPER_ARCHITECTURES or 0 < (gguf.get("total") or 0) < 1e8:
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
    return {
        "id": repo,
        "base": base if "/" in base else "",
        "author": item.get("author") or author,
        "name": name,
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "updated": item.get("lastModified") or item.get("createdAt") or "",
        "pipeline": item.get("pipeline_tag") or "",
        "gated": bool(item.get("gated")),
        "params": int(gguf.get("total") or 0),
        "architecture": gguf.get("architecture") or "",
        "context_length": int(gguf.get("context_length") or 0),
        "vision": "image-text-to-text" == item.get("pipeline_tag")
        or any(t in ("vision", "image-text-to-text", "multimodal") for t in tags),
        "cannot_chat": cannot_chat(item, _gguf_names(item.get("siblings"), "rfilename")),
    }


def cannot_chat(item: dict, files: list[str] | None) -> str:
    """Why nobody can chat with a repository's models, as a sentence; "" if one can or may."""
    return _CANNOT_CHAT.get(_not_for_chat(item, files), "")


def _gguf_names(listing: Any, key: str) -> list[str] | None:
    """The names of the GGUF files in one of Hugging Face's file lists; None if there is no list."""
    if not isinstance(listing, list):
        return None
    names = [str(f.get(key) or "") for f in listing if isinstance(f, dict)]
    return [name for name in names if name.lower().endswith(".gguf")]


def search_hf(query: str = "", sort: str = "trending", limit: int = 30) -> list[dict]:
    """GGUF repositories on the Hub matching *query* that one can chat with, most relevant first.

    One that can't chat is in it only when *query* is its full name, and says so (`cannot_chat`).
    """
    query = (query or "").strip()[:120]
    sort_key = SORTS.get(sort, "trendingScore")
    limit = max(1, min(int(limit or 30), 100))

    def fetch() -> list[dict]:
        params: list[tuple[str, str]] = [
            ("filter", "gguf"),
            ("sort", sort_key),
            ("direction", "-1"),
            ("limit", str(limit)),
        ]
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
        found = [s for s in (_repo_summary(i) for i in data if isinstance(i, dict)) if s]
        return [s for s in found if not s["cannot_chat"] or s["id"].lower() == query.lower()]

    return _cached(f"search\0{query.lower()}\0{sort_key}\0{limit}", fetch)


# What a re-upload adds to the name of the model it repackages: the format, the quantization
# and the "imatrix" marker some quantizers use. Stripped so two uploads of one model compare
# equal; parameter counts and words like "coder" or "instruct" are left, since those are
# different models.
_REPACK_RX = re.compile(
    r"[-_.](?:gguf|imatrix|i1|I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|FP16|F32)(?=$|[-_.])", re.IGNORECASE
)


def _model_key(summary: dict) -> str:
    base = str(summary.get("base") or "")
    name = base.rsplit("/", 1)[-1] if base else str(summary.get("name") or "")
    previous = None
    while previous != name:
        previous, name = name, _REPACK_RX.sub("", name)
    return re.sub(r"[^a-z0-9]+", "", name.lower()) or str(summary.get("id") or "").lower()


def group_repos(results: list[dict]) -> list[dict]:
    """One entry per model: re-uploads of the same weights fold under a single row.

    A popular model is quantized and uploaded by a dozen accounts, and a search used to show
    all of them one after another. Repositories that declare the same base model (or, when they
    declare none, whose names differ only by packaging) become one entry with the rest under
    `variants`, most downloaded first, so nothing is hidden for good. The model's own maker
    leads when they publish a GGUF; otherwise the most downloaded upload does. Groups keep the
    position of their first member, so the Hub's ranking survives.
    """
    groups: dict[str, list[dict]] = {}
    for item in results:
        groups.setdefault(_model_key(item), []).append(item)
    out = []
    for members in groups.values():
        maker = ""
        for member in members:
            base = str(member.get("base") or "")
            if base:
                maker = base.split("/", 1)[0].lower()
                break

        def rank(member: dict) -> tuple[int, int]:
            own = bool(maker) and str(member.get("author") or "").lower() == maker
            return (0 if own else 1, -int(member.get("downloads") or 0))

        ordered = sorted(members, key=rank)
        out.append({**ordered[0], "variants": [dict(m) for m in ordered[1:]]})
    return out


_INCOMPLETE = "Parts of it are missing on Hugging Face, so it can't be downloaded"


def fit_quants(info: dict, hw: hardware.Hardware, **model: Any) -> dict:
    """`hf_files` output with a fit per file, and the recommendation for this computer.

    *model* is what else is known for `hardware.verdict`: the architecture, the context asked for.
    Returns a copy: the listing it is given is cached and shared between requests.
    """
    model["name"] = info.get("repo") or ""
    quants = [
        {**q, **hardware.verdict(hw, int(q.get("size") or 0), **model)}
        if q.get("downloadable", True)
        else {**q, "fit": "unknown", "fit_note": _INCOMPLETE}
        for q in info["quants"]
    ]
    return {**info, "quants": quants, "recommended": _recommended(quants)}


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
    return {**info, "quants": quants, "recommended": _recommended(quants)}


def _recommended(quants: list[dict]) -> str:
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
_SIZE_RX = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)([bm])(?![a-z0-9])", re.IGNORECASE)
_TIMES = {"b": 1e9, "m": 1e6}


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
        or _is_table_file(path)
    )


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


def _is_that_model(repo: str, model: dict) -> bool:
    """Whether the files are large enough to hold the model that they are named after.

    One bit for each parameter is the least there is. "Qwen4-35B-A3B" files of 0.3 MB steer that
    model, and others of 0.4 GB are a piece of it for an engine of its own.
    """
    name = f"{repo} {model['files'][0]}".lower()
    sizes = [float(n) * _TIMES[unit] for n, unit in _SIZE_RX.findall(name)]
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
        with requests.get(url, headers=headers, timeout=_HF_TIMEOUT, stream=True) as r:
            return next(r.iter_content(65536), b"") if r.status_code == 206 else b""
    except requests.RequestException as exc:
        raise HubError(
            "Hugging Face could not be reached. Check your internet connection."
        ) from exc


# What Hugging Face reports when the one file it looked at goes with a model and isn't one.
_HELPER_ARCHITECTURES = frozenset(
    {"clip", "mmproj", "controlvector", "dflash", "dflash2", "eagle3", "imatrix", "strata-ple"}
)


def _described(repo: str) -> dict:
    """What Hugging Face says about a repository, as in a search result."""
    expand = [("expand[]", field) for field in _EXPAND]
    found = _cached(f"about\0{repo}", lambda: _hf_get(f"/models/{repo}", expand))
    return found if isinstance(found, dict) else {}


def architecture(model: str) -> str:
    """The architecture of a Hugging Face model, by its Ollama name or repository; "" if unknown."""
    match = re.match(r"^(?:(?:hf\.co|huggingface\.co)/)?([^/:]+/[^/:]+)(?::.*)?$", model, re.I)
    if not match or not valid_repo(match[1]):
        return ""
    repo = match[1]

    def fetch() -> str:
        gguf = _described(repo).get("gguf")
        reported = str(gguf.get("architecture") or "") if isinstance(gguf, dict) else ""
        if reported and reported not in _HELPER_ARCHITECTURES:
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
    names = []
    for model in models:
        stem, quant = _stem(model["files"][0]), model["quant"]
        at = stem.upper().rfind(quant) if quant else -1
        rest = stem if at < 0 else stem[:at].rstrip("-_. ") + stem[at + len(quant) :]
        names.append((stem, at if at >= 0 else len(stem), rest.lower()))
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


def _pick_projector(files: list[dict]) -> dict | None:
    """The vision part to go with a model: F16 where there is a choice, as Ollama's own is."""
    order = ["F16", "BF16", "F32"]
    return min(
        files,
        key=lambda f: (
            order.index(q) if (q := quant_of(f["path"])) in order else len(order),
            f["path"],
        ),
        default=None,
    )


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
    projector = _pick_projector([f for path, f in files.items() if _is_projector(path)])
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
        projector = False
        for entry in tree:
            if not isinstance(entry, dict) or entry.get("type") != "file":
                continue
            path = str(entry.get("path") or "")
            if not path.lower().endswith(".gguf"):
                continue
            # Vision projectors ride along with the model; Ollama fetches the
            # one it needs, so they aren't a choice the user makes.
            if _is_projector(path):
                projector = True
                continue
            # Hugging Face hands out the helpers too, if a tag happens to name one first.
            paths.append(path)
            raw_lfs = entry.get("lfs")
            lfs: dict = raw_lfs if isinstance(raw_lfs, dict) else {}
            file = {"path": path, "size": int(entry.get("size") or lfs.get("size") or 0)}
            if _is_table_file(path):
                tables.append(file)
            elif not _is_helper_file(path):
                files.append(file)
        models = _without_parts(_models(files))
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
        quants = sorted(models, key=lambda m: (m["size"], m["label"]))
        return {
            "repo": repo,
            "url": f"https://huggingface.co/{repo}",
            "quants": quants,
            "recommended": _recommended(quants),
            "vision": projector,
        }

    return _cached(f"files\0{repo}", fetch)


def repository(repo: str) -> dict:
    """`hf_files` with what else is known about the model.

    Its `architecture`, the longest context it takes (`context_length`), and why one `cannot_chat`
    with it; "" or 0 where nothing is known.
    """
    info = hf_files(repo)
    try:
        about = {**_described(repo), "id": repo}
    except HubError as exc:
        _log.info("could not read about %s: %s", repo, exc)
        about = {"id": repo}
    gguf = about.get("gguf")
    return {
        **info,
        "architecture": architecture(repo),
        "context_length": int(gguf.get("context_length") or 0) if isinstance(gguf, dict) else 0,
        "cannot_chat": cannot_chat(about, _gguf_names(about.get("siblings"), "rfilename")),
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
        "desc": "Thinking Machines' small mixture of experts for chat, code and images.",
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
        "desc": "Google's open family beside Gemini: reasoning, coding and images, from laptops up.",
        "sizes": {"e2b": 7.2, "e4b": 9.6, "12b": 7.7, "26b": 18, "31b": 20},
        "caps": ["vision", "tools", "thinking"],
        "arch": "gemma4",
        "mixtures": ["26b"],
    },
    {
        "name": "qwen3.5",
        "desc": "Alibaba's multimodal family in every size: chat, code, vision and reasoning.",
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
        "desc": "Trained for coding agents, and strong at it for its size.",
        "sizes": {"9b": 6.7, "35b": 23, "122b": 77},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen35",
        "mixtures": ["35b", "122b"],
    },
    {
        "name": "mistral-5-nano",
        "desc": "Mistral AI's 95B mixture of experts, for computers with a lot of memory.",
        "sizes": {"95b-a7b": 58},
        "caps": ["vision", "tools", "thinking"],
        "arch": "nemochonk",
    },
    {
        "name": "qwen3.6",
        "desc": "Qwen update focused on agentic coding.",
        "sizes": {"27b": 17, "35b": 24},
        "caps": ["vision", "tools", "thinking"],
        "arch": "qwen35",
        "mixtures": ["35b"],
    },
    {
        "name": "nemotron-3.5-lightning",
        "desc": "NVIDIA's quick mixture of experts for agents.",
        "sizes": {"30b": 25},
        "caps": ["tools", "thinking"],
        "arch": "nemotron_h_moe",
    },
    {
        "name": "nemotron-3.5-bolt",
        "desc": "NVIDIA's 74B mixture of experts, packed to fit in 24 GB.",
        "sizes": {"74b-a9b-iq2": 24},
        "caps": ["vision", "tools", "thinking"],
        "arch": "nemotron_h_moe",
    },
    {
        "name": "qwen3",
        "desc": "Dense and mixture-of-experts models with a switchable thinking mode.",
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
        "desc": "Alibaba's coding and agentic models, built for long tool-calling sessions.",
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
        "desc": "Liquid AI's mixtures of experts, quick even without a graphics card.",
        "sizes": {"8b": 5.2, "24b": 14.5},
        "caps": ["tools", "thinking"],
        "arch": "lfm2moe",
    },
    {
        "name": "glm-4.7-flash",
        "desc": "Z.ai's 30B mixture of experts for code and tools.",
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


# Words in a model's name about who made it, which build it is or how it was packed.
_ASIDE = frozenset(
    {"gguf", "it", "instruct", "chat", "latest", "preview", "imatrix", "i1", "ud", "mtp", "qat"}
    | {"qad", "gsq", "rco", "nvidia", "meta", "google", "microsoft", "openai", "mistralai", "ibm"}
)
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
        if not size and re.fullmatch(r"e?\d+(?:\.\d+)?[bm]", word):
            size = word
        elif (
            word not in _ASIDE and not _ASIDE_RX.fullmatch(word) and not _QUANT_TOKEN_RX.match(word)
        ):
            words.append(re.sub(r"[^a-z0-9]", "", word))
    return [word for word in words if word], size


def identity(name: str) -> tuple[str, str]:
    """A model's family and size, whoever packed it and whichever engine has it.

    ("qwen4", "35b") is Ollama's "qwen4:35b-a3b", "hf.co/unsloth/Qwen4-35B-A3B-GGUF:Q8_0" and
    Magnitude's "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/….gguf". The size is "" where the name
    doesn't tell it. A changed model ("…-abliterated") is a family of its own.
    """
    words, size = _name_parts(name)
    return "".join(words), size


def _installed(entry: dict, size: str, have: Iterable[dict]) -> str:
    """What a size of a library family is called on this computer; "" if it isn't here."""
    family, wanted = identity(_library_name(entry, size))
    for model in have:
        name = str(model["name"])
        found, its_size = identity(name)
        if found != family:
            continue
        if not its_size:  # "gemma4:latest" is the one it is as large as
            bytes_ = int(model.get("size") or 0)
            same = size == min(entry["sizes"], key=lambda s: abs(_about(entry, s) - bytes_))
        else:
            same = its_size == wanted
        if same:
            return name
    return ""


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
    chosen = {
        "best": (
            best,
            "The most capable model that runs well on this computer."
            if known and not big
            else "The most capable model that stays quick on this computer."
            if known
            else "A safe start for most computers.",
        ),
        "alt": (alt, "The best from another maker for this computer."),
        "fast": (fast, "Answers quicker, for everyday questions."),
        "code": (code, "Trained for writing and fixing code."),
        "vision": (vision, "Reads images and screenshots."),
        "big": (big, hardware.patience(machine)),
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
                "why": why,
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


def _library_matches(query: str) -> list[dict]:
    """The library families that somebody can mean by *query*, the likeliest first.

    People remember "gpt oss", "Deep Seek R1" or "llama 3.1 8b" and paste commands and addresses,
    and each of those found nothing while the text had to stand in a name as it was typed.
    """
    at = read_pasted(query)
    text = f"hf.co/{at['hub']}" if "hub" in at else at.get("name") or at["words"]
    words, size = _name_parts(text)
    if not words and not size:  # words like "chat" and "google" say nothing about which it is
        words = _words(text)
        if text and not words:  # in letters that no model's name has
            return []
    typed = "".join(words)

    def rank(entry: dict) -> int | None:
        """How well *entry* fits, 0 for the very name; None when it doesn't."""
        parts = re.findall(r"[a-z]+|\d+", entry["name"])
        # "llama31", "31", "1": how the name goes on from the beginning of each word.
        rest = ["".join(parts[i:]) for i in range(len(parts))]
        own, about = _stems(entry["name"]), _stems(" ".join([entry["desc"], *entry["caps"]]))

        def begins(word: str, among: list[str]) -> bool:
            stem = _ENDING_RX.sub("", word)
            return any(other.startswith(stem) for other in among)

        def named(word: str) -> bool:
            inside = len(word) > 2 and any(word in part for part in parts)
            return inside or any(r.startswith(word) for r in rest) or begins(word, own)

        if words and all(map(named, words)):
            return 0 if rest[0] == typed else 1 if rest[0].startswith(typed) else 2
        return 3 if all(named(word) or begins(word, about) for word in words) else None

    def other_size(entry: dict) -> bool:
        sizes = [identity(_library_name(entry, s))[1] for s in entry["sizes"]]
        return bool(size) and size not in sizes

    ranks = [(rank(entry), other_size(entry), entry) for entry in OLLAMA_LIBRARY]
    fitting = [r for r in ranks if r[0] is not None and (words or not r[1])]
    found = [entry for _, _, entry in sorted(fitting, key=lambda r: r[:2])]
    if not found and words:  # a version that there isn't: "llama 4"
        family = re.match(r"[a-z]{3,}", words[0])
        found = [e for e in OLLAMA_LIBRARY if family and e["name"].startswith(family[0])]
    if not found:  # a slip of the finger: "qwem3"
        names = {re.sub(r"[^a-z0-9]", "", e["name"]): e for e in OLLAMA_LIBRARY}
        found = [names[n] for n in difflib.get_close_matches(typed, names, n=3, cutoff=0.75)]
    # Nobody can chat with an embedding model: they are for who asks for nothing else.
    return [entry for entry in found if "embedding" not in entry["caps"]] or found


def search_library(
    query: str = "",
    hw: hardware.Hardware | None = None,
    context: int = hardware.DEFAULT_CONTEXT,
) -> list[dict]:
    """The library families that fit *query* by name, then by description, judged for *hw*.

    `about` (bytes), `fits` and `fit_notes` have an answer for every size, under "" for a family
    without named ones, and `best` is the largest model that runs well.
    """
    out = []
    for entry in _library_matches(query):
        verdicts = {
            s: library_verdict(entry, s, hw or hardware.Hardware(), context) for s in entry["sizes"]
        }
        good = [size for size, verdict in verdicts.items() if verdict["fit"] == "good"]
        out.append(
            {
                **{key: entry[key] for key in ("name", "desc", "caps")},
                "sizes": [size for size in entry["sizes"] if size],
                "about": {size: _about(entry, size) for size in entry["sizes"]},
                "fits": {size: verdict["fit"] for size, verdict in verdicts.items()},
                "fit_notes": {size: verdict["fit_note"] for size, verdict in verdicts.items()},
                "best": good[-1] if good else "",
                "url": f"https://ollama.com/library/{entry['name']}",
            }
        )
    return out


# ----------------------------------------------------------- downloads --


class _Interrupted(Exception):
    """Ollama's stream ended without "success": it closed, crashed or restarted."""


def pull_key(model: str) -> str:
    """One key per model: Ollama lists `qwen3:latest` where a person types `qwen3`."""
    return (model or "").strip().lower().removesuffix(":latest")


class _Run:
    """One download from the click to its end: what its worker knows and the page doesn't need.

    A cancel and a quick new start are two runs of one model, and only the newer one may
    touch the row the page sees.
    """

    def __init__(self, model: str, anyway: bool) -> None:
        self.model = model
        self.anyway = anyway
        self.cancel = threading.Event()
        # Ollama reports progress per layer (digest). Summing every layer it has
        # mentioned gives one bar that only moves forward, instead of a bar that
        # refills for each blob. It lives across retries for the same reason.
        self.layers: dict[str, tuple[int, int]] = {}
        self.plan: pull_repair.Plan | None = None  # every file and its size, if that is known
        # Whether the model was installed before this download; None if Ollama can't say.
        self.had: bool | None = None
        # Every byte is here. From now on Ollama sees it through, whoever hangs up.
        self.finishing = False
        self.installed = False  # and now it has: only our own check is left
        self.over = False

    def progress(self) -> dict[str, int]:
        done, sizes = zip(*self.layers.values()) if self.layers else ((), ())
        return {"completed": sum(done), "total": sum(sizes)}


class PullManager:
    """Ollama pulls running in the background, with progress the page can poll.

    `client_factory` returns an object with `pull_stream(name)` — the real
    OllamaClient in the gateway, a fake in tests. `on_change` runs after a pull
    finishes successfully, so the gateway can refresh its model list.

    Downloads fail for many reasons and most of them pass (Dec 2026: a Windows
    user hit "a plethora" of errors). A dropped connection, a corrupted piece,
    a rate limit or an Ollama that restarted for its own update are retried
    here with growing waits, and Ollama keeps the layers it already has, so a
    retry continues instead of starting over. A download that was cancelled or given
    up on leaves nothing on the disk (`track`, see `pull_cleanup`). The budget refills whenever an
    attempt moved the bar forward, so a long download on flaky Wi-Fi isn't
    given up on just because it dropped five times in an hour. What can't pass
    by waiting (no such model, a gated repo, a full disk, an Ollama too old for
    the model) fails at once with a sentence saying what to do.
    `ensure_ollama`, when given, is asked to start Ollama when nothing answers.
    `plan` says what a model is made of before any of it is fetched, `prepare` runs before
    every attempt, and `repair` when Ollama trips over its own damaged leftovers (it returns
    whether it fixed any): see `pull_repair`.
    `split` returns the event stream for a model stored in several files, which Ollama
    can't pull by itself, and None for any other: see `split_models`.
    `check` says why a model can't run here ("" if it can), before gigabytes are spent on
    finding out; `start(anyway=True)` skips it.
    `track` returns the `pull_cleanup.Unfinished` that notes a download's files.
    `ollama_downloads` puts all of these together for a real Ollama.
    """

    # Seconds a finished entry stays visible. A failed one stays until it is dismissed or
    # retried: a download left running used to fail and be gone, reason and all, by the
    # time anyone looked.
    _KEEP_FINISHED = 300.0
    RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0, 15.0, 30.0)
    # Waits between tries at deleting files Ollama (or antivirus) still has open.
    CLEANUP_DELAYS: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 60.0)
    MAX_ATTEMPTS = 30  # a ceiling over every refill, so nothing retries forever

    def __init__(
        self,
        client_factory: Callable[[], Any],
        on_change: Callable[[], None] | None = None,
        *,
        ensure_ollama: Callable[[], bool] | None = None,
        retry_delays: tuple[float, ...] | None = None,
        load_check: Callable[[str, threading.Event], str | None] | None = None,
        plan: Callable[[str], pull_repair.Plan | None] | None = None,
        prepare: Callable[[str, threading.Event], Any] | None = None,
        repair: Callable[[], Any] | None = None,
        split: Callable[[str, threading.Event], Any] | None = None,
        check: Callable[[str], str] | None = None,
        track: Callable[[str], Any] | None = None,
    ) -> None:
        self._client_factory = client_factory
        self._on_change = on_change
        self._ensure_ollama = ensure_ollama
        # After a download: can Ollama actually start it? (None = yes, else why not.) It is
        # given the cancel event, because loading a big model can take longer than anyone waits.
        self._load_check = load_check
        self._plan = plan
        self._prepare = prepare
        self._repair = repair
        self._split = split
        self._check = check
        self._track = track
        self._tracked: dict[str, Any] = {}  # model -> the files of its running download
        # Held while files are deleted, and while a new download looks at what is there.
        self._files = threading.Lock()
        self._delays = self.RETRY_DELAYS if retry_delays is None else tuple(retry_delays)
        self._lock = threading.Lock()
        self._pulls: dict[str, dict] = {}
        self._runs: dict[str, _Run] = {}

    def start(self, model: str, label: str = "", anyway: bool = False) -> dict:
        model = clean_model_name(model)
        if not valid_model_name(model):
            raise ValueError(
                "That isn't a model name. Use one like qwen3:8b, or paste the address of "
                "the model's page on ollama.com or huggingface.co."
            )
        with self._lock:
            current = self._pulls.get(model)
            if current and current["state"] == "running":
                return dict(current)
            entry = {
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
                "attempt": 1,
                "started": time.time(),
                "finished": 0.0,
            }
            self._pulls[model] = entry
            run = _Run(model, anyway)
            earlier = self._runs.get(model)
            if earlier is not None and not earlier.over:
                # Cancelled a moment ago and still winding down. If Ollama has installed the
                # model meanwhile, that was this download's doing, not the person's.
                run.had = earlier.had
            self._runs[model] = run
        threading.Thread(target=self._work, args=(run,), name="cagentic-pull", daemon=True).start()
        return dict(entry)

    def cancel(self, model: str) -> bool:
        # The entry lands in "cancelled" now rather than when the worker next
        # hears from Ollama: a stalled connection can stay silent for many
        # minutes, and "Cancelling…" for that long reads as a hang. The worker
        # still closes the connection (which is what stops Ollama) when it wakes,
        # and it can't overwrite a newer entry, because each run owns its event.
        with self._lock:
            run = self._runs.get(model)
            entry = self._pulls.get(model)
            if not run or not entry or entry["state"] != "running":
                return False
            run.cancel.set()
            if run.installed:  # it is all here and stays: only the check afterwards is skipped
                entry.update(state="done", status="Ready to use", finished=time.time())
            else:
                entry.update(state="cancelled", status="Cancelled", finished=time.time())
        return True

    def dismiss(self, model: str) -> None:
        with self._lock:
            entry = self._pulls.get(model)
            if entry and entry["state"] != "running":
                self._pulls.pop(model, None)
                self._runs.pop(model, None)

    def list(self) -> list[dict]:
        now = time.time()
        with self._lock:
            for name in [
                n
                for n, e in self._pulls.items()
                if e["state"] in ("done", "cancelled") and now - e["finished"] > self._KEEP_FINISHED
            ]:
                self._pulls.pop(name, None)
                self._runs.pop(name, None)
            return sorted((dict(e) for e in self._pulls.values()), key=lambda e: e["started"])

    def active(self) -> bool:
        with self._lock:
            return any(e["state"] == "running" for e in self._pulls.values())

    def _update(self, run: _Run, **changes: Any) -> None:
        with self._lock:
            entry = self._pulls.get(run.model)
            # Only the run that owns this entry may change it: after a cancel and
            # a quick new start, the old worker is still winding down.
            # A cancelled entry is already final, so it stays as the person left it.
            if entry is not None and self._runs.get(run.model) is run:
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
        if reason:
            self._update(
                run,
                state="error",
                status="Not downloaded",
                error=f"Not downloaded. {reason}",
                blocked=True,
                finished=time.time(),
            )
        return bool(reason)

    def _work(self, run: _Run) -> None:
        try:
            if run.anyway or not self._blocked(run):
                self._end(run, *self._download(run))
        finally:
            run.over = True

    def _download(self, run: _Run) -> tuple[str, str, str]:
        """Every connection it takes: (state, the sentence for the person, Ollama's words)."""
        self._begin_tracking(run)
        model, cancel, layers = run.model, run.cancel, run.layers
        failures = 0
        attempt = 0
        repaired = False
        while True:
            attempt += 1
            before = sum(c for c, _ in layers.values())
            try:
                return self._attempt(run), "", ""
            except Exception as exc:  # the worker must always land in a final state
                if cancel.is_set():
                    return "cancelled", "", ""
                raw = str(exc) or exc.__class__.__name__
                friendly, retryable = explain_pull_error(raw, model)
                _log.warning("pull of %s failed (attempt %d): %s", model, attempt, raw)
                if self._repair is not None and not repaired:
                    if pull_repair.is_damaged_leftover(raw):
                        repaired = True  # once: if it didn't help, more of it won't
                        self._update(run, status="Clearing a damaged leftover…")
                        try:
                            if self._repair():
                                continue
                        except Exception:
                            _log.warning("clearing leftovers failed", exc_info=True)
                unreachable = exc.__class__.__name__ == "OllamaUnreachableError"
                if sum(c for c, _ in layers.values()) > before:
                    failures = 0  # it was getting somewhere: a fresh budget
                failures += 1
                if not retryable or failures > len(self._delays) or attempt >= self.MAX_ATTEMPTS:
                    return "error", friendly, raw[:600]
                if unreachable and self._ensure_ollama is not None:
                    self._update(run, status="Starting Ollama…")
                    try:
                        self._ensure_ollama()
                    except Exception:
                        _log.debug("starting Ollama for a download failed", exc_info=True)
                delay = self._delays[failures - 1]
                self._update(
                    run,
                    attempt=attempt + 1,
                    status=f"{friendly} Trying again in {delay:g}s…",
                )
                if cancel.wait(delay):
                    return "cancelled", "", ""
                self._update(run, status="Reconnecting…")

    def _end(self, run: _Run, state: str, error: str, detail: str) -> None:
        """What is left to do once Ollama is done, or was stopped, and what the row says then."""
        model = run.model
        if state == "done":
            with self._lock:
                run.installed = not run.cancel.is_set()
            if not run.installed:
                self._cancelled_too_late(run)
                return
            if self._owns(run):
                tracked = self._tracked.pop(model, None)
                if tracked is not None:
                    tracked.finished()
            self._changed()
        warning = ""
        if state == "done" and self._load_check is not None:
            # Mete, Dec 2026: a Hugging Face model downloaded fine, then every chat
            # failed with "unknown projector type". Better to say so here, where
            # deleting it is one click, than in the first reply.
            self._update(run, status="Downloaded. Making sure it runs…")
            try:
                warning = self._load_check(model, run.cancel) or ""
            except Exception:
                _log.debug("load check after pull failed", exc_info=True)
        left = False
        if state == "error" and run.layers:
            self._update(run, status="Removing the unfinished download…")
            gone = self._discard(run)
            left = gone is False
            if gone is not None:
                error += (
                    " What had arrived was removed, so a retry starts over."
                    if gone
                    else " What had arrived is still being removed."
                )
        final_status = {
            "done": "Downloaded, but Ollama can't run it" if warning else "Ready to use",
            "cancelled": "Cancelled",
            "error": "Download failed",
        }[state]
        self._update(
            run,
            state=state,
            status=final_status,
            error=error,
            detail=detail,
            warning=warning,
            finished=time.time(),
        )
        if state == "cancelled" and self._owns(run):
            self._say(run, "Cancelled. Removing what had arrived…")
            gone = self._discard(run)
            left = gone is False
            self._say(run, "Cancelled. Nothing was kept." if gone else "Cancelled")
        if left:
            self._keep_discarding(run, state)

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                _log.debug("model list refresh after pull failed", exc_info=True)

    def _cancelled_too_late(self, run: _Run) -> None:
        """Ollama had every byte when Cancel was pressed, and installed the model regardless."""
        for delay in (*self.CLEANUP_DELAYS, None):
            with self._files:  # held, so that a new download of it waits and starts clean
                if not self._owns(run):
                    return  # wanted again
                if run.had is not False:
                    break  # an update of a model that was here: that one isn't half of anything
                try:
                    self._client_factory().delete_model(run.model)
                except Exception:
                    _log.warning("deleting the cancelled %s failed", run.model, exc_info=True)
                else:
                    tracked = self._tracked.pop(run.model, None)
                    if tracked is not None:
                        tracked.finished()
                    self._say(run, "Cancelled. Nothing was kept.")
                    return
            if delay is None:
                self._say(run, "Cancelled too late: it is installed. Delete it under Installed.")
                self._changed()
                return
            time.sleep(delay)
        tracked = self._tracked.pop(run.model, None)
        if tracked is not None:
            tracked.finished()
        self._say(run, "Ready to use. It had already finished when you cancelled.", state="done")
        self._changed()

    # -- leaving nothing behind --

    def _owns(self, run: _Run) -> bool:
        with self._lock:
            return self._runs.get(run.model, run) is run

    def _say(self, run: _Run, status: str, **changes: Any) -> None:
        with self._lock:
            entry = self._pulls.get(run.model)
            if entry is not None and self._runs.get(run.model) is run:
                entry.update(status=status, **changes)

    def _begin_tracking(self, run: _Run) -> None:
        if self._track is None:
            return
        try:
            with self._files:
                if self._owns(run):
                    self._tracked[run.model] = self._track(run.model)
        except Exception:
            _log.warning("can't note the files of %s", run.model, exc_info=True)

    def _discard(self, run: _Run) -> bool | None:
        """Delete what a stopped download brought in; False if some of it is still there.

        None when there was nothing to delete, or no way to (an Ollama on another computer).
        """
        model = run.model
        with self._files:
            tracked = self._tracked.get(model)
            if tracked is None or not self._owns(run):
                return None  # nothing noted, or a newer download of it took the files over
            others = [t for name, t in list(self._tracked.items()) if name != model]
            try:
                gone = tracked.discard(lambda digest: any(digest in t.seen for t in others))
            except Exception:
                _log.warning("clearing the download of %s failed", model, exc_info=True)
                gone = False
            if gone:
                self._tracked.pop(model, None)
            return gone if tracked.touched or not gone else None

    def _keep_discarding(self, run: _Run, state: str) -> None:
        for delay in self.CLEANUP_DELAYS:
            time.sleep(delay)
            if self._discard(run) is not False:
                if state == "cancelled":
                    self._say(run, "Cancelled. Nothing was kept.")
                return
        with self._files:
            if self._owns(run):
                self._tracked.pop(run.model, None)
        if state == "cancelled":
            self._say(
                run, "Cancelled. Some files are still in use, so Cagentic removes them later."
            )

    def clear_interrupted(self) -> int:
        """Clear what downloads cut off by a quit or a power cut left on the disk."""
        with self._files:
            return pull_cleanup.clear_interrupted(lambda model: model in self._tracked)

    def _look_ahead(self, run: _Run, client: Any) -> None:
        """Learn every file of the download before it begins; raises when they can't fit."""
        # Ollama has to be up: only it knows which files are here, and where.
        if self._plan is None or run.plan is not None or run.had is None:
            return
        plan = self._plan(run.model)
        if plan is None:
            return
        room = None
        try:
            have = {digest for digest in plan.files if client.has_blob(digest)}
            tracked = self._tracked.get(run.model)
            if tracked is not None:
                tracked.saw(*plan.files)
                room = tracked.room(plan.files)
        except Exception:
            _log.warning("could not look ahead at %s", run.model, exc_info=True)
            return
        run.plan = plan
        for digest, size in plan.files.items():
            run.layers[digest] = (size if digest in have else 0, size)
        self._update(run, **run.progress())
        if room is not None:
            needed, free, folder = room
            free = max(0, free - self._promised(run))
            if needed > free:
                raise RuntimeError(pull_repair.no_room(needed, free, folder))

    def _promised(self, run: _Run) -> int:
        """Bytes the other running downloads are still going to write."""
        with self._lock:
            return sum(
                max(0, e["total"] - e["completed"])
                for name, e in self._pulls.items()
                if e["state"] == "running" and self._runs.get(name) is not run
            )

    def _was_installed(self, client: Any, model: str) -> bool | None:
        try:
            names = {pull_key(str(m.get("name"))) for m in client.list_models_detailed()}
        except Exception:
            _log.debug("couldn't ask whether %s is installed", model, exc_info=True)
            return None
        return pull_key(model) in names

    def _attempt(self, run: _Run) -> str:
        """One connection to Ollama: "done" or "cancelled", or an exception."""
        model, cancel, layers = run.model, run.cancel, run.layers
        client = self._client_factory()
        if run.had is None:
            run.had = self._was_installed(client, model)
        stream = self._split(model, cancel) if self._split is not None else None
        if stream is None:
            self._look_ahead(run, client)
            if self._prepare is not None and not cancel.is_set():
                try:
                    self._prepare(model, cancel)
                except Exception:
                    _log.warning("preparing the pull of %s failed", model, exc_info=True)
        try:
            if cancel.is_set():
                return "cancelled"
            if stream is None:
                stream = client.pull_stream(model)
            for event in stream:
                status = str(event.get("status") or "")
                if status.startswith(("verifying", "writing", "removing")):
                    run.finishing = True
                if cancel.is_set():
                    if not run.finishing:
                        return "cancelled"
                    # Hanging up doesn't stop Ollama any more: it goes on to install the model.
                    # So see it through, and delete the model then (`_cancelled_too_late`).
                    self._say(run, "Cancelled. Removing it once Ollama has checked the files…")
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                digest = event.get("digest")
                tracked = self._tracked.get(model)
                if tracked is not None:
                    tracked.saw(str(digest or event.get("stored") or ""))
                if digest and event.get("total"):
                    layers[str(digest)] = (
                        int(event.get("completed") or 0),
                        int(event.get("total") or 0),
                    )
                self._update(run, status=_friendly_status(status), **run.progress())
                if status == "success":
                    return "done"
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


def ollama_downloads(
    client: Callable[[], Any],
    *,
    on_change: Callable[[], None] | None = None,
    ensure_ollama: Callable[[], bool] | None = None,
    may_load: Callable[[Any, str], bool] | None = None,
) -> PullManager:
    """The downloads of the Ollama that *client* returns, with all the help they get.

    In one place, because the app, its first-run screen and the terminal each put this
    together for themselves, and each lacked something the others had learned.

    `may_load(client, model)` says whether a model may be loaded for a moment to see that it
    runs. Without it, only while nothing else is in memory.
    """
    from . import ollama_support, split_models  # both import this module

    plans: dict[str, pull_repair.Plan | None] = {}

    def plan(name: str) -> pull_repair.Plan | None:
        plans[name] = found = pull_repair.plan(name)
        return found

    def repair() -> int:
        ollama = client()
        return pull_repair.clear_damaged_leftovers(ollama.host, folder=ollama.models_folder())

    def runs(name: str, cancel: threading.Event) -> str | None:
        """Why Ollama can't run what it has just downloaded; None when it can, or may."""
        ollama = client()
        problem = ollama_support.why_not(ollama, ollama.architecture(name)) or None
        # Ollama's own library holds what Ollama runs. A file from Hugging Face can hold anything.
        if problem is None and name.lower().startswith(("hf.co/", "huggingface.co/")):
            if may_load(ollama, name) if may_load else not ollama.loaded_models():
                problem = ollama.load_check(name, cancel)
        ollama_support.remember_failure(ollama, name, problem)
        return problem

    return PullManager(
        client,
        on_change,
        ensure_ollama=ensure_ollama,
        load_check=runs,
        check=lambda name: ollama_support.why_not(client(), architecture(name)),
        plan=plan,
        prepare=lambda name, cancel: pull_repair.hand_over_small_files(
            client(), name, cancel, plans.get(name)
        ),
        repair=repair,
        track=lambda name: pull_cleanup.Unfinished(client(), name),
        split=lambda name, cancel: split_models.pull(client(), name, cancel),
    )


def _friendly_status(status: str) -> str:
    s = status.lower()
    if s.startswith("pulling manifest"):
        return "Fetching manifest…"
    if s.startswith("pulling") or s.startswith("downloading"):
        return "Downloading…"
    if s.startswith("verifying"):
        return "Verifying…"
    if s.startswith("writing manifest") or s.startswith("removing"):
        return "Finishing up…"
    if s == "success":
        return "Ready to use"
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


def explain_pull_error(message: str, model: str = "") -> tuple[str, bool]:
    """(what to tell the person, whether trying again can help) for a pull error.

    The texts matched are Ollama's own (its registry client, Hugging Face's
    answers relayed through it, Go's network errors on Windows and Unix) and
    the client's connection messages. The order matters: the specific ones come
    first, because a network error often quotes an address or a status that a
    later rule would misread.

    Nothing raw gets through. An error nobody has met yet is called that, and is
    retried: it used to be shown as it came and given up on at once, which turned
    every new wording of a passing fault into a dead end.
    """
    m = (message or "").lower()
    hub = _has(f"{model} {message}".lower(), "hf.co", "huggingface")
    # -- this computer --
    room = re.search(
        r"not enough space: (\d+) bytes needed in (.*), (\d+) bytes free", message or ""
    )
    if room:
        drive = re.match(r"([A-Za-z]:)", room[2])
        where = f"drive {drive[1].upper()}" if drive else "the drive Ollama saves models on"
        return (
            f"This download needs {fmt_bytes(int(room[1]))} of disk space, and {where} has "
            f"{fmt_bytes(int(room[3]))} free. Free some space or delete a model you no longer "
            "use, then try again.",
            False,
        )
    if _has(m, "no space left", "not enough space", "disk full", "disk quota", "insufficient"):
        return (
            "There isn't enough disk space for this model. Free some space or delete "
            "a model you no longer use, then try again.",
            False,
        )
    if _has(m, "file too large", "file size exceeds", "file size limit"):
        return (
            "The drive Ollama saves models on can't hold a file this big. That is usual for "
            "FAT32 drives: move Ollama's models folder to another drive.",
            False,
        )
    if _has(
        m,
        "input/output error",
        "i/o device error",
        "cyclic redundancy",
        "corrupted and unreadable",
    ):
        return (
            "The drive Ollama saves models on reported a read or write error. Check the "
            "drive, or move Ollama's models folder to another one.",
            False,
        )
    if _has(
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
        return (
            "Ollama can't write to its models folder. Check in Ollama's settings that the "
            "folder exists, that its drive is connected, and that you may write there.",
            False,
        )
    if _has(m, "being used by another process", "access is denied", "sharing violation"):
        return (
            "Another program had the model file open (often antivirus scanning it).",
            True,
        )
    if _has(m, "invalid character '\\x00'") or m.strip() == "eof":
        return (
            "A leftover from an earlier download is damaged, and Ollama trips over it. Delete "
            "the files with “-partial” in their name from the “blobs” folder inside Ollama's "
            "models folder, then try again.",
            False,
        )
    # -- the network --
    if _has(m, "x509", "certificate", "unknown authority"):
        return (
            "Ollama couldn't verify the download server's certificate. A VPN, proxy or "
            "antivirus that inspects HTTPS usually causes this: let Ollama through it.",
            False,
        )
    if _has(m, "proxyconnect", "proxy authentication") or _code(m, 407):
        return (
            "Ollama couldn't get through this computer's proxy. Check the proxy address and "
            "sign-in, then restart Ollama.",
            False,
        )
    if _has(
        m,
        "looking for beginning of value",
        "unexpected end of json",
        "gave http response to https client",
    ):
        return (
            "Something on this network answered instead of the download server, such as a "
            "Wi-Fi sign-in page, a VPN or a web filter. Open any website to check.",
            True,
        )
    # Hugging Face's own 401 names huggingface.co while Ollama asked hf.co. That is how a
    # gated or missing repo really arrives (seen on Mete-PC, Dec 2026), not a bad network.
    if _has(m, "redirect target not allowed", "blocked redirect") or re.search(
        r'realm host "(?!huggingface\.co"|hf\.co")[^"]', m
    ):
        return (
            "This network sent Ollama to an address it doesn't trust. A VPN or a DNS filter "
            "usually causes this: turn it off for the download.",
            True,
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
        return (
            "Ollama can't reach the download server. Check your internet connection, and any "
            "firewall or VPN.",
            True,
        )
    if _has(m, "nothing is listening", "connection refused", "actively refused", "10061"):
        return ("Ollama isn't running. If it doesn't start by itself, open it.", True)
    # -- the model --
    if _has(
        m,
        "newer version of ollama",
        "requires a newer version",
        "update ollama",
        "requires ollama version",
    ):
        return (
            "This model needs a newer Ollama than the one installed. "
            "Update Ollama from ollama.com/download, then download it again.",
            False,
        )
    if _has(m, "split model is gated"):
        return (
            "This model is gated or private on Hugging Face and comes in several files. "
            "Cagentic can only download those from open repositories.",
            False,
        )
    if _has(m, "sharded", "split gguf", "split across"):
        return (
            "This model comes in several files, and Cagentic couldn't tell which ones belong "
            "together. Open its page under Models and pick a size from the list.",
            False,
        )
    if _has(m, "not a valid quantization", "invalid quantization", "quantization scheme"):
        return (
            "That quantization isn't in this repository. Pick another size from the list.",
            False,
        )
    if _has(m, "not gguf", "compatible with llama.cpp", "no gguf"):
        return ("This repository has no GGUF file Ollama can use.", False)
    if _has(m, "mlx support", "mlx runtime", "no compatible manifest"):
        return (
            "There is no version of this model that Ollama can run on this computer. "
            "Pick another size or another model.",
            False,
        )
    if _has(m, "no location header"):
        return (
            "Ollama couldn't fetch one of this model's files, because the server sent it in a "
            "way Ollama doesn't accept.",
            True,
        )
    if _has(
        m, "gated", "unauthorized", "access to model", "authentication required", "realm host"
    ) or _code(m, 401, 403):
        if hub:
            return (
                "Hugging Face won't hand over this model: it is gated, private or no longer "
                "there. If its page asks you to accept a licence, accept it, add your Ollama "
                "key at huggingface.co/settings/keys, then try again.",
                False,
            )
        return (
            "The download server refused access to this model. It may be private or gated, or "
            "a VPN or firewall is in the way.",
            False,
        )
    if _code(m, 451):
        return ("This model isn't available where you are.", False)
    if _has(m, "invalid model name", "invalid reference", "invalid model path", "unqualified"):
        return ("Ollama doesn't accept that model name.", False)
    if _has(m, "file does not exist", "manifest unknown", "not found", "no such model") or _code(
        m, 404
    ):
        return ("That model or size wasn't found. Check the name and try again.", False)
    # -- usually passes --
    if _has(m, "digest mismatch", "size mismatch", "checksum"):
        return ("A downloaded piece was damaged.", True)
    if _has(m, "too many requests", "rate limit") or _code(m, 429):
        return ("The download server is limiting downloads right now.", True)
    if _server_error(m) or _has(m, "service unavailable", "bad gateway", "internal server error"):
        return ("The download server is having problems.", True)
    if _has(m, "closed the download"):
        return ("Ollama closed or restarted during the download.", True)
    if _has(m, "stopped responding", "didn't answer in time"):
        return ("Ollama stopped answering.", True)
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
        return ("The connection to the download server dropped.", True)
    return ("The download stopped, and Ollama gave a reason Cagentic doesn't know.", True)
