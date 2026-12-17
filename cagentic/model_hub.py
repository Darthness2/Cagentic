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

import logging
import re
import threading
import time
from typing import Any, Callable

import requests

from . import hardware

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

# The first of these a repo has is what the browser recommends. Q4_K_M is the
# quality/size point both Ollama and LM Studio default to.
_PREFERRED_QUANTS = (
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_S",
    "IQ4_XS",
    "Q4_0",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "MXFP4",
)

_QUANT_TOKEN_RX = re.compile(
    r"^(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|FP16|F32|MXFP4(?:_MOE)?|TQ\d_\d)$", re.IGNORECASE
)
_SHARD_RX = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)


class HubError(RuntimeError):
    """A catalogue request failed; the message is fit to show the user."""


def valid_repo(repo: str) -> bool:
    return bool(_REPO_RX.match(repo or "")) and ".." not in repo


def valid_model_name(name: str) -> bool:
    return bool(_MODEL_RX.match(name or "")) and ".." not in name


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


def _hf_get(path: str, params: Any = None) -> Any:
    from . import __version__

    try:
        r = requests.get(
            f"{HF_API}{path}",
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
    try:
        return r.json()
    except ValueError as exc:
        raise HubError("Hugging Face returned an unreadable response.") from exc


# ----------------------------------------------------------- Hugging Face --

_QUANTIZED_OF = "base_model:quantized:"

_EXPAND = ("author", "downloads", "likes", "gated", "lastModified", "pipeline_tag", "tags", "gguf")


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
    }


def search_hf(query: str = "", sort: str = "trending", limit: int = 30) -> list[dict]:
    """GGUF repositories on the Hub matching *query*, most relevant first."""
    query = (query or "").strip()[:120]
    sort_key = SORTS.get(sort, "trendingScore")
    limit = max(1, min(int(limit or 30), 60))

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
        return [s for s in (_repo_summary(i) for i in data if isinstance(i, dict)) if s]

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


def fit_quants(info: dict, hw: hardware.Hardware) -> dict:
    """`hf_files` output with a fit per file and the recommendation moved to one that fits.

    Returns a copy: the listing it is given is cached and shared between requests.
    """
    quants = [{**q, "fit": hardware.fit(hw, int(q.get("size") or 0))} for q in info["quants"]]
    recommended = info.get("recommended") or ""
    # Ollama refuses split (sharded) GGUFs from Hugging Face, so one is never the
    # suggestion: on a 32 GB Mac (Dec 2026) the pick was a 35 GB two-file quant
    # that failed the moment it was clicked.
    pullable = [q for q in quants if not q.get("split")]
    for wanted in ("good", "slow"):
        fitting = [q for q in pullable if q["fit"] == wanted]
        if fitting:
            best = min(fitting, key=lambda q: (_quant_rank(q["quant"]), -int(q["size"] or 0)))
            recommended = best["model"]
            break
    else:
        # Nothing is known to fit. If that is because nothing fits, the smallest file is the
        # only honest suggestion; if the machine is unknown, the usual default stands.
        if pullable and all(q["fit"] == "no" for q in pullable):
            recommended = min(pullable, key=lambda q: int(q["size"] or 0))["model"]
        elif not pullable:
            recommended = ""
    return {**info, "quants": quants, "recommended": recommended}


def quant_of(filename: str) -> str:
    """The quantization label in a GGUF filename ('' when there isn't one).

    'Qwen2.5-7B-Instruct-Q4_K_M.gguf' → 'Q4_K_M'; unsloth's dynamic quants keep
    their prefix ('…-UD-Q4_K_XL.gguf' → 'UD-Q4_K_XL') because a repo usually
    carries both and Ollama's tag has to pick one.
    """
    base = filename.rsplit("/", 1)[-1]
    stem = _SHARD_RX.sub("", base)
    stem = re.sub(r"\.gguf$", "", stem, flags=re.IGNORECASE)
    tokens = re.split(r"[.\-]", stem)
    for i in range(len(tokens) - 1, -1, -1):
        if _QUANT_TOKEN_RX.match(tokens[i]):
            quant = tokens[i].upper()
            if i > 0 and tokens[i - 1].upper() == "UD":
                quant = "UD-" + quant
            return quant
    return ""


def _quant_rank(quant: str) -> int:
    try:
        return _PREFERRED_QUANTS.index(quant)
    except ValueError:
        return len(_PREFERRED_QUANTS)


def _bits(quant: str) -> float:
    """Rough bits per weight, only used to order the list small → large."""
    q = quant.replace("UD-", "")
    if q in ("F32",):
        return 32
    if q in ("F16", "BF16", "FP16"):
        return 16
    if q.startswith("MXFP4"):
        return 4.25
    m = re.match(r"I?Q(\d)", q) or re.match(r"TQ(\d)", q)
    return float(m.group(1)) if m else 99


# Files a repo ships beside the model that are not a model to chat with: draft heads
# for speculative decoding (unsloth's MTP/ folder, `mtp-…`, `dflash-…`, `draft-…`).
# unsloth/Qwen4-35B-A3B-GGUF (Dec 2026) had a 240 MB `MTP/dflash-…-Q4_K_M.gguf`
# that became the "Q4_K_M" row and the recommendation, beside 35 GB split models.
_HELPER_DIRS = {"mtp", "draft", "drafts"}
_HELPER_PREFIXES = ("mtp-", "dflash-", "draft-")


def _is_helper_file(path: str) -> bool:
    parts = path.lower().split("/")
    return any(d in _HELPER_DIRS for d in parts[:-1]) or parts[-1].startswith(_HELPER_PREFIXES)


def hf_files(repo: str) -> dict:
    """The downloadable quantizations of one GGUF repo, with an Ollama tag each."""
    if not valid_repo(repo):
        raise HubError("That isn't a valid Hugging Face repository id.")

    def fetch() -> dict:
        tree = _hf_get(f"/models/{repo}/tree/main", {"recursive": "true"})
        if not isinstance(tree, list):
            raise HubError("Hugging Face returned an unexpected file list.")
        groups: dict[str, dict] = {}
        projector = False
        for entry in tree:
            if not isinstance(entry, dict) or entry.get("type") != "file":
                continue
            path = str(entry.get("path") or "")
            if not path.lower().endswith(".gguf"):
                continue
            # Vision projectors ride along with the model; Ollama fetches the
            # one it needs, so they aren't a choice the user makes.
            if "mmproj" in path.lower().rsplit("/", 1)[-1]:
                projector = True
                continue
            if _is_helper_file(path):
                continue
            raw_lfs = entry.get("lfs")
            lfs: dict = raw_lfs if isinstance(raw_lfs, dict) else {}
            size = int(entry.get("size") or lfs.get("size") or 0)
            quant = quant_of(path)
            key = quant or path.rsplit("/", 1)[-1]
            group = groups.setdefault(
                key, {"quant": quant, "label": quant or key, "size": 0, "files": []}
            )
            group["size"] += size
            group["files"].append(path)
        quants = []
        for group in groups.values():
            group["split"] = len(group["files"]) > 1
            group["model"] = f"hf.co/{repo}:{group['quant']}" if group["quant"] else ""
            quants.append(group)
        # A file whose name carries no quant label can only be pulled untagged,
        # which Ollama resolves itself — offer that only when it's unambiguous.
        if len(quants) == 1 and not quants[0]["model"]:
            quants[0]["model"] = f"hf.co/{repo}"
        quants = [q for q in quants if q["model"]]
        quants.sort(key=lambda q: (_bits(q["quant"]), q["size"]))
        recommended = min(
            (q for q in quants if not q["split"]),
            key=lambda q: (_quant_rank(q["quant"]), q["size"]),
            default=None,
        )
        return {
            "repo": repo,
            "url": f"https://huggingface.co/{repo}",
            "quants": quants,
            "recommended": recommended["model"] if recommended else "",
            "vision": projector,
        }

    return _cached(f"files\0{repo}", fetch)


# ------------------------------------------------------- Ollama library --

# Curated from ollama.com/library (Dec 2026). Each entry is a family; `sizes` are
# its parameter tags, pulled as `<name>:<size>`. Capabilities mirror the badges
# the library shows. Ordered by what someone setting up a local assistant most
# likely wants, not by raw popularity.
OLLAMA_LIBRARY: list[dict] = [
    {
        "name": "qwen3.5",
        "desc": "Alibaba's open multimodal family: chat, code, vision and reasoning in one model.",
        "sizes": ["0.8b", "2b", "4b", "9b", "27b", "35b", "122b"],
        "caps": ["vision", "tools", "thinking"],
    },
    {
        "name": "gemma4",
        "desc": "Google's newest multi-size family for reasoning, coding and multimodal work.",
        "sizes": ["e2b", "e4b", "12b", "26b", "31b"],
        "caps": ["vision", "tools", "thinking"],
    },
    {
        "name": "gpt-oss",
        "desc": "OpenAI's open-weight models for reasoning and agentic tasks.",
        "sizes": ["20b", "120b"],
        "caps": ["tools", "thinking"],
    },
    {
        "name": "qwen3",
        "desc": "Dense and mixture-of-experts models with a switchable thinking mode.",
        "sizes": ["0.6b", "1.7b", "4b", "8b", "14b", "30b", "32b", "235b"],
        "caps": ["tools", "thinking"],
    },
    {
        "name": "qwen3.6",
        "desc": "Qwen update focused on agentic coding.",
        "sizes": ["27b", "35b"],
        "caps": ["vision", "tools", "thinking"],
    },
    {
        "name": "qwen3-coder",
        "desc": "Alibaba's coding and agentic models, built for long tool-calling sessions.",
        "sizes": ["30b", "480b"],
        "caps": ["tools"],
    },
    {
        "name": "deepseek-r1",
        "desc": "DeepSeek's open reasoning models that think before they answer.",
        "sizes": ["1.5b", "7b", "8b", "14b", "32b", "70b", "671b"],
        "caps": ["tools", "thinking"],
    },
    {
        "name": "gemma3",
        "desc": "Google's most capable model that still runs on a single GPU.",
        "sizes": ["270m", "1b", "4b", "12b", "27b"],
        "caps": ["vision"],
    },
    {
        "name": "llama3.2",
        "desc": "Meta's small models for fast answers on modest hardware.",
        "sizes": ["1b", "3b"],
        "caps": ["tools"],
    },
    {
        "name": "llama3.1",
        "desc": "Meta's general-purpose family, from laptop to datacentre sizes.",
        "sizes": ["8b", "70b", "405b"],
        "caps": ["tools"],
    },
    {
        "name": "llama3.3",
        "desc": "A 70B model that performs close to far larger Llamas.",
        "sizes": ["70b"],
        "caps": ["tools"],
    },
    {
        "name": "qwen3-vl",
        "desc": "Qwen's vision-language models for images, screenshots and documents.",
        "sizes": ["2b", "4b", "8b", "30b", "32b", "235b"],
        "caps": ["vision", "tools", "thinking"],
    },
    {
        "name": "qwen2.5-coder",
        "desc": "Qwen 2.5 tuned for code generation and repair.",
        "sizes": ["0.5b", "1.5b", "3b", "7b", "14b", "32b"],
        "caps": ["tools"],
    },
    {
        "name": "mistral-nemo",
        "desc": "A 12B model with a 128k context window, built with NVIDIA.",
        "sizes": ["12b"],
        "caps": ["tools"],
    },
    {
        "name": "mistral",
        "desc": "Mistral AI's fast, capable 7B model.",
        "sizes": ["7b"],
        "caps": ["tools"],
    },
    {
        "name": "phi4",
        "desc": "Microsoft's 14B model, strong at reasoning for its size.",
        "sizes": ["14b"],
        "caps": [],
    },
    {
        "name": "glm-ocr",
        "desc": "Multimodal OCR for complex documents, tables and forms.",
        "sizes": [],
        "caps": ["vision", "tools"],
    },
    {
        "name": "minicpm-v",
        "desc": "Compact vision-language model for image understanding.",
        "sizes": ["8b"],
        "caps": ["vision"],
    },
    {
        "name": "smollm2",
        "desc": "Tiny models that run almost anywhere.",
        "sizes": ["135m", "360m", "1.7b"],
        "caps": ["tools"],
    },
    {
        "name": "dolphin3",
        "desc": "Instruction-tuned general assistant based on Llama 3.1 8B.",
        "sizes": ["8b"],
        "caps": [],
    },
    {
        "name": "nomic-embed-text",
        "desc": "Text embeddings with a large context window, for search and memory.",
        "sizes": [],
        "caps": ["embedding"],
    },
    {
        "name": "qwen3-embedding",
        "desc": "Qwen3-based multilingual text embeddings.",
        "sizes": ["0.6b", "4b", "8b"],
        "caps": ["embedding"],
    },
    {
        "name": "bge-m3",
        "desc": "BAAI's multilingual embedding model.",
        "sizes": ["567m"],
        "caps": ["embedding"],
    },
]


# Bytes per parameter of the 4-bit build Ollama serves by default (qwen3:8b is 5.2 GB for
# 8.2B parameters). Only used to sort library sizes into what fits; the download shows the
# real size as it runs.
_Q4_BYTES_PER_PARAM = 0.65


def tag_params(tag: str) -> float:
    """The parameter count a size tag names: '8b' is 8e9, '270m' is 2.7e8, 'e4b' is 4e9."""
    match = re.search(r"(\d+(?:\.\d+)?)([bm])$", (tag or "").lower())
    if not match:
        return 0.0
    return float(match.group(1)) * (1e9 if match.group(2) == "b" else 1e6)


def tag_bytes(tag: str) -> int:
    return int(tag_params(tag) * _Q4_BYTES_PER_PARAM)


def library_fits(entry: dict, hw: hardware.Hardware) -> tuple[dict[str, str], str]:
    """Each size of a library family as a fit, and the largest that runs well ('' if none)."""
    fits = {size: hardware.fit(hw, tag_bytes(size)) for size in entry["sizes"]}
    good = [size for size in entry["sizes"] if fits[size] == "good"]
    return fits, max(good, key=tag_bytes, default="")


def _is_general(entry: dict) -> bool:
    name = entry["name"]
    return (
        "tools" in entry["caps"]
        and "embedding" not in entry["caps"]
        and not any(word in name for word in ("coder", "ocr", "embed", "-vl"))
    )


def _maker(name: str) -> str:
    match = re.match(r"[a-z]+", name)
    return match.group(0) if match else name


# With nothing read from the machine, suggest what an 8 GB laptop without a graphics card
# could load. It is labelled "unknown" rather than "runs well".
_REFERENCE = hardware.Hardware(ram=8 * hardware.GB)


def recommend(hw: hardware.Hardware) -> list[dict]:
    """A handful of library models picked for this machine, the main suggestion first.

    Roles: `best` (the largest general model that runs well), `alt` (the same from another
    maker, because models differ in voice as much as in size), `fast` (a step down, for quick
    answers), `code`, and `vision` when the main pick can't read images. Every pick is a tag
    from `OLLAMA_LIBRARY`, sized by `hardware.fit`, so nothing is suggested that the same
    page would then mark as too big.
    """
    known = hw.ram > 0
    machine = hw if known else _REFERENCE
    picks: list[dict] = []
    taken: set[str] = set()

    def add(entry: dict, size: str, role: str, why: str) -> None:
        model = f"{entry['name']}:{size}"
        if model in taken:
            return
        taken.add(model)
        picks.append(
            {
                "model": model,
                "family": entry["name"],
                "role": role,
                "why": why,
                "desc": entry["desc"],
                "caps": list(entry["caps"]),
                "size": tag_bytes(size),
                "fit": "good" if known else "unknown",
            }
        )

    general = [e for e in OLLAMA_LIBRARY if _is_general(e)]
    best_entry: dict | None = None
    best_size = ""
    for entry in general:
        size = library_fits(entry, machine)[1]
        if size:
            best_entry, best_size = entry, size
            break
    if best_entry is None:
        return picks
    add(
        best_entry,
        best_size,
        "best",
        f"The largest {best_entry['name']} that runs well on this computer."
        if known
        else "A safe start for most computers.",
    )

    for entry in general:
        if _maker(entry["name"]) == _maker(best_entry["name"]):
            continue
        size = library_fits(entry, machine)[1]
        if size:
            add(entry, size, "alt", "A different maker's model of about the same weight.")
            break

    smaller = [
        s
        for s in best_entry["sizes"]
        if 0 < tag_bytes(s) <= tag_bytes(best_size) * 0.6
        and tag_params(s) >= 1e9
        and hardware.fit(machine, tag_bytes(s)) == "good"
    ]
    if smaller:
        add(
            best_entry,
            max(smaller, key=tag_bytes),
            "fast",
            "Smaller and quicker, for everyday questions.",
        )

    for entry in OLLAMA_LIBRARY:
        if "coder" not in entry["name"]:
            continue
        size = library_fits(entry, machine)[1]
        if size:
            add(entry, size, "code", "Tuned for writing and fixing code.")
            break

    if "vision" not in best_entry["caps"]:
        for entry in OLLAMA_LIBRARY:
            if "vision" not in entry["caps"] or "ocr" in entry["name"]:
                continue
            size = library_fits(entry, machine)[1]
            if size:
                add(entry, size, "vision", "Reads images and screenshots.")
                break
    return picks


def search_library(query: str = "") -> list[dict]:
    """Library families whose name or description mention *query*."""
    q = (query or "").strip().lower()
    out = []
    for entry in OLLAMA_LIBRARY:
        if q and q not in entry["name"].lower() and q not in entry["desc"].lower():
            continue
        out.append({**entry, "url": f"https://ollama.com/library/{entry['name']}"})
    return out


# ----------------------------------------------------------- downloads --


class PullManager:
    """Ollama pulls running in the background, with progress the page can poll.

    `client_factory` returns an object with `pull_stream(name)` — the real
    OllamaClient in the gateway, a fake in tests. `on_change` runs after a pull
    finishes successfully, so the gateway can refresh its model list.
    """

    _KEEP_FINISHED = 300.0  # seconds a finished entry stays visible

    def __init__(
        self,
        client_factory: Callable[[], Any],
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self._client_factory = client_factory
        self._on_change = on_change
        self._lock = threading.Lock()
        self._pulls: dict[str, dict] = {}
        self._cancels: dict[str, threading.Event] = {}

    def start(self, model: str, label: str = "") -> dict:
        model = (model or "").strip()
        if not valid_model_name(model):
            raise ValueError("That isn't a valid model name.")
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
                "started": time.time(),
                "finished": 0.0,
            }
            self._pulls[model] = entry
            cancel = threading.Event()
            self._cancels[model] = cancel
        thread = threading.Thread(
            target=self._run, args=(model, cancel), name="cagentic-pull", daemon=True
        )
        thread.start()
        return dict(entry)

    def cancel(self, model: str) -> bool:
        with self._lock:
            event = self._cancels.get(model)
            entry = self._pulls.get(model)
            if not event or not entry or entry["state"] != "running":
                return False
            event.set()
            entry["status"] = "Cancelling…"
        return True

    def dismiss(self, model: str) -> None:
        with self._lock:
            entry = self._pulls.get(model)
            if entry and entry["state"] != "running":
                self._pulls.pop(model, None)
                self._cancels.pop(model, None)

    def list(self) -> list[dict]:
        now = time.time()
        with self._lock:
            for name in [
                n
                for n, e in self._pulls.items()
                if e["state"] != "running" and now - e["finished"] > self._KEEP_FINISHED
            ]:
                self._pulls.pop(name, None)
                self._cancels.pop(name, None)
            return sorted((dict(e) for e in self._pulls.values()), key=lambda e: e["started"])

    def active(self) -> bool:
        with self._lock:
            return any(e["state"] == "running" for e in self._pulls.values())

    def _update(self, model: str, **changes: Any) -> None:
        with self._lock:
            entry = self._pulls.get(model)
            if entry is not None:
                entry.update(changes)

    def _run(self, model: str, cancel: threading.Event) -> None:
        # Ollama reports progress per layer (digest). Summing every layer it has
        # mentioned gives one bar that only moves forward, instead of a bar that
        # refills for each blob.
        layers: dict[str, tuple[int, int]] = {}
        state, error = "done", ""
        stream = None
        try:
            stream = self._client_factory().pull_stream(model)
            for event in stream:
                if cancel.is_set():
                    state = "cancelled"
                    break
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                status = str(event.get("status") or "")
                digest = event.get("digest")
                if digest and event.get("total"):
                    layers[str(digest)] = (
                        int(event.get("completed") or 0),
                        int(event.get("total") or 0),
                    )
                completed = sum(c for c, _ in layers.values())
                total = sum(t for _, t in layers.values())
                self._update(
                    model, status=_friendly_status(status), completed=completed, total=total
                )
            else:
                if cancel.is_set():
                    state = "cancelled"
        except Exception as exc:  # the worker must always land in a final state
            state, error = "error", _friendly_error(str(exc) or exc.__class__.__name__)
        finally:
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:
                    pass
        final_status = {
            "done": "Ready to use",
            "cancelled": "Cancelled. Downloading again resumes where it stopped.",
            "error": "Download failed",
        }[state]
        self._update(model, state=state, status=final_status, error=error, finished=time.time())
        if state == "done" and self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                _log.debug("model list refresh after pull failed", exc_info=True)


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


def _friendly_error(message: str) -> str:
    m = message.lower()
    if "file does not exist" in m or "not found" in m:
        return "That model or quantization wasn't found. Check the name and try again."
    if "split" in m or "sharded" in m:
        return "This quantization is split across several files, which Ollama can't pull from Hugging Face. Pick a smaller one."
    if "unauthorized" in m or "gated" in m or "401" in m or "403" in m:
        return "This repository is gated. Accept its licence on Hugging Face and add your Ollama key to your Hugging Face account first."
    if "no space" in m or "disk" in m:
        return "There isn't enough disk space for this model."
    return message[:400]
