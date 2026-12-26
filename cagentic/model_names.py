"""What a model is called wherever a person reads it.

The page and Python each had a way of their own: "Loading SmolLM2-135M-Instruct was cancelled"
stood under a header that says "SmolLM2 135M Instruct", and a sentence about "qwen4:35b-a3b" meant
the "Qwen4 35B A3B" of every list. `title` is the page's `modelTitle` (app.js), rule for rule. The
page keeps a copy because it names models before anything of the gateway's has arrived; a test in
`tests/test_using_a_model.py` runs both over the same names, so a change here belongs there too.

Where somebody has to type the name (`ollama pull …`) or a program compares it, the spec itself is
what counts, not this.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from typing import NamedTuple

_WORDS = {
    **{"deepseek": "DeepSeek", "gpt": "GPT", "oss": "OSS", "glm": "GLM", "lfm": "LFM"},
    **{"bge": "BGE", "vl": "VL", "ocr": "OCR", "moe": "MoE", "qwq": "QwQ", "qat": "QAT"},
    **{"smollm": "SmolLM", "minicpm": "MiniCPM", "codellama": "Code Llama", "llava": "LLaVA"},
    **{"olmo": "OLMo", "starcoder": "StarCoder", "exaone": "EXAONE", "tinyllama": "TinyLlama"},
    **{"embeddinggemma": "EmbeddingGemma", "codegemma": "CodeGemma", "medgemma": "MedGemma"},
    # Every model offered for chat is tuned to follow instructions; Google spells that "-it".
    **{"it": "", "latest": "", "gguf": "", "i1": ""},
}
_FLAGS = re.IGNORECASE | re.ASCII
# Families written with a space before the version ("Gemma 3"), unlike "Qwen3".
_SPACED = re.compile(
    r"(gemma|llama|mistral|mixtral|ministral|magistral|devstral|codestral|phi|granite|falcon"
    r"|command|hermes|dolphin|small|nemotron|yi|glm|olmo|exaone)(\d.*)",
    _FLAGS,
)
# "24GB" is the graphics card a file was made to fit, beside a download of 22 GB.
_BUILD = re.compile(
    r"(?:^|[-_.:@])((?:ud-)?(?:i?q\d+(?:_[a-z0-9]+)*|(?:bf|fp?)(?:16|32)|mxfp\d\w*|int[48]|[48]bit|\d+gb))\Z",
    _FLAGS,
)
_OF_A_CLOUD = re.compile(r"claude-|chatgpt|gpt-\d|o\d", _FLAGS)


class Parts(NamedTuple):
    """What a spec says about itself: a readable title, who published it, which build of it."""

    title: str = ""
    owner: str = ""
    build: str = ""
    provider: str = ""


def _word(word: str) -> str:
    if (low := word.lower()) in _WORDS:
        return _WORDS[low]
    if re.fullmatch(r"\d+(\.\d+)?[bmk]|[ae]\d+b", word, _FLAGS):
        return word.upper()
    if re.fullmatch(r"\d+x\d+b", word, _FLAGS):
        return word[:-1].lower() + "B"
    if spaced := _SPACED.fullmatch(word):
        return f"{_word(spaced[1])} {spaced[2]}"
    # "lfm2.5" and "smollm3" are LFM2.5 and SmolLM3, with the version right behind the name.
    versioned = re.fullmatch(r"([a-z]+)(\d.*)", word, _FLAGS)
    if versioned and (family := _WORDS.get(versioned[1].lower())):
        return family + versioned[2]
    return word if re.search(r"[A-Z]", word) else word[:1].upper() + word[1:]


def _words(text: str) -> str:
    said = " ".join(filter(None, map(_word, re.split(r"[-_\s]+", text))))
    return re.sub(r"\bGPT OSS\b", "GPT-OSS", said, count=1, flags=re.ASCII)


def _cloud(name: str) -> tuple[str, str]:
    """The title and the date of one of OpenAI's or Anthropic's own models."""
    dated = re.fullmatch(r"(.*?)-(\d{8}|\d{4}-\d{2}-\d{2}|latest)", name, re.ASCII)
    if dated:
        name = dated[1]
    build = dated[2] if dated and dated[2] != "latest" else ""
    if name.lower().startswith("claude-"):
        # claude-haiku-4-5 is Claude Haiku 4.5, and claude-3-5-sonnet is Claude 3.5 Sonnet.
        name = re.sub(r"(\d)-(\d)(?!\d)", r"\1.\2", name, flags=re.ASCII)
        return " ".join(w[:1].upper() + w[1:] for w in name.split("-")), build
    name = re.sub(r"^(chat)?gpt-", lambda m: "ChatGPT-" if m[1] else "GPT-", name, flags=_FLAGS)
    head = re.fullmatch(r"(\S*?\d\w*(?:\.\d+)?)-(.*)", name, re.ASCII)
    if not head:
        return name, build
    # OpenAI writes "GPT-5.5 mini", and "GPT-5.5 Codex".
    rest = (w if w in ("mini", "nano", "preview") else _word(w) for w in head[2].split("-"))
    return " ".join([head[1], *rest]), build


@functools.lru_cache(maxsize=4096)
def parts(spec: str) -> Parts:
    cloud = re.fullmatch(r"(openai|anthropic):(.*)", spec)
    provider = cloud[1] if cloud else ""
    # A service in OpenAI's place has names of its own: "qwen/qwen3-8b", or the path of a file.
    way = re.split(r"[\\/]", re.sub(r"\.gguf\Z", "", cloud[2], flags=_FLAGS)) if cloud else []
    own = way.pop() if way else ""
    owner = way[0] if len(way) == 1 else ""
    if _OF_A_CLOUD.match(own):
        title_, build = _cloud(own)
        return Parts(title_, owner, build, provider)
    name, tag, build = own if cloud else spec.removeprefix("ollama:"), "", ""
    big = re.fullmatch(r"magnitude:hf:([^/]+)/([^/]+)(?:/(.*))?", name, _FLAGS)
    hub = re.fullmatch(r"(?:hf\.co|huggingface\.co)/([^/]+)/([^/:]+)(?::(.*))?", name, _FLAGS)
    if found := big or hub:
        owner, name, build = found[1], found[2], found[3] or ""
        if big:
            file = _BUILD.search(re.sub(r"(-\d{5}-of-\d{5})?\.gguf\Z", "", build, flags=_FLAGS))
            build = file[1] if file else ""
        # bartowski names a repository after both: "Qwen_Qwen3-0.6B", "google_gemma-3-12b-it".
        both = re.fullmatch(r"([A-Za-z0-9-]+)_(.+)", name)
        if both and (owner == "bartowski" or both[2].lower().startswith(both[1].lower())):
            name = both[2]
    elif found := re.fullmatch(r"magnitude:local:(.+):[^:]*", name, _FLAGS):
        name = found[1]
    else:
        *folders, last = name.removeprefix("magnitude:").split("/")
        owner = owner or (folders[-1] if folders and folders[-1] != "library" else "")
        name, _, tag = last.partition(":")
        if found := _BUILD.search(tag):
            build, tag = found[1], tag[: found.start()]
    name = re.sub(r"[-_.]gguf\Z", "", name, flags=_FLAGS)
    while (found := _BUILD.search(name)) and found.start():
        build, name = build or found[1], name[: found.start()]
    # A name somebody typed ("My model") is already written for people.
    title_ = name if re.search(r"\s", name) else _words(f"{name} {tag}") or name
    # "UD" says who squeezed it, which is not what tells two builds apart.
    build = "" if build.lower() == "latest" else re.sub(r"^ud-", "", build, flags=_FLAGS).upper()
    return Parts(title_, owner, build, provider)


def _key(spec: str) -> str:
    """One key per model, as the page has it (`mbKey`)."""
    key = re.sub(r"^huggingface\.co/", "hf.co/", spec.lower().removeprefix("ollama:"))
    return key.removesuffix(":latest")


def title(spec: str, others: Iterable[str] = ()) -> str:
    """What *spec* is called: "Qwen4 35B A3B" for "qwen4:35b-a3b" and for
    "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M".

    With another build of it among *others* it is "Qwen4 35B A3B (Q4_K_M)", or both would read
    the same.
    """
    spec = spec or ""
    me, key, big = parts(spec), _key(spec), spec.startswith("magnitude:")
    twins = [
        (parts(other), other.startswith("magnitude:") == big)
        for other in others
        if parts(other)[::3] == me[::3] and _key(other) != key  # the same title and provider
    ]
    if not twins or not spec:
        return me.title
    engine = "Magnitude" if big else "Ollama"
    same = [(twin.owner, ours) for twin, ours in twins if twin.build == me.build]
    alike = [ours for owner, ours in same if owner == me.owner]
    if not any(ours for _, ours in twins):
        # One that was downloaded for both engines, such as "LFM2.5-350M-GGUF:Q4_K_M" and
        # "LFM2.5-350M-Q4_K_M.gguf", which is what they were called.
        apart = engine
    elif any(alike):
        # "qwen3:8b" and a copy of it called "qwen3-8b": then it is how they are spelled.
        apart = re.sub(r"^(ollama|openai|magnitude:local):|:latest\Z", "", spec.rpartition("/")[2])
    else:
        owner = me.owner if len(same) > len(alike) else ""
        apart = ", ".join(filter(None, [me.build, owner, engine if alike else ""]))
    return f"{me.title} ({apart})" if apart else me.title
