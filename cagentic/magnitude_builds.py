"""Magnitude's own versions of models, and what is better about them.

The makers of Magnitude, the second local engine, put out builds of other people's models under
`magnitudedev` on Hugging Face. On the page of a model they stood among two dozen uploads that all
looked alike (Mete, Dec 2026: "right now it just looks like any other lab's version"), and they were
handed to Ollama, which can't open half of them and leaves out what makes the others quick.

What is said about one has to be true on the computer it is read on, so there are only three kinds
of reason, each with its source:

  * **It fits.** `hardware`'s own rule, for this file and for the usual one beside it.
  * **A helper guesses ahead.** Magnitude's documentation (`magnitude docs speculative-methods`).
    It says itself that the gain differs, so no number is promised.
  * **It is close to the original.** What Magnitude measured and published on the model's page,
    and said to be theirs. Only for models listed in `_MEASURED`; about the rest nothing is said.

A leaf: it knows names and numbers, and imports only `hardware`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from . import hardware

OWNER = "magnitudedev"

# The formats of Magnitude's own, by the bits each parameter has. No other engine opens them, and
# Magnitude itself only since the version Cagentic installs (`magnitude.TESTED_VERSION`): 0.3.51
# said "Uses type 10103 weights, which Magnitude doesn't support yet".
_ELASTIC_RX = re.compile(r"(?<![A-Z0-9])EQ([1-8])(?![A-Z0-9])", re.IGNORECASE)
_HELPERS = frozenset({"dflash", "dflash2", "dspark", "lilicorr", "mtp"})

# Magnitude keeps a conversation as long as fits, from this many tokens up to the model's own limit
# (`magnitude docs custom-models`). Ollama's context length is nothing to it: with that at 1024K,
# a 12 GB file "needed 61 GB".
LEAST_CONTEXT = 32768

# How often a file picks the same next word as the full-size model, in percent: "Top-1" in the
# tables on Magnitude's pages, read on Dec 31, 2026. `usual` is the file most people take instead,
# from the same table, with the part that reads pictures in its size as in ours.
_MEASURED: dict[str, dict[str, Any]] = {
    "muse-glimmer-1.5-30b": {
        "same": {"EQ2": 87.36, "EQ3": 92.15, "EQ4": 95.07, "IQ2_XXS": 88.45, "IQ3_XXS": 92.48},
        "usual": {"name": "Meta’s own 4-bit file", "size": 17_350_000_000, "same": 90.26},
    },
    "qwen4-35b-a3b": {"same": {"EQ1": 80.03, "EQ2": 85.61, "EQ3": 89.32, "EQ4": 91.11}},
    "nemochonk-nano-95b-a7b-preview": {"same": {"IQ3_XXS": 95.04, "IQ2_XXS": 91.10}},
}


def is_ours(repo: str) -> bool:
    """Whether *repo* ("owner/name") is one of Magnitude's own."""
    return repo.partition("/")[0].lower() == OWNER


def elastic_bits(name: str) -> int:
    """The bits of a file in Magnitude's own format, by its name or label; 0 for any other."""
    found = _ELASTIC_RX.search(name)
    return int(found[1]) if found else 0


def hint(label: str) -> str:
    """What "EQ3" means, for somebody who has never seen it."""
    bits = elastic_bits(label)
    return f"{bits}-bit" if bits else ""


def has_helper(tags: Iterable[str]) -> bool:
    """Whether the tags of a repository name a model that guesses ahead for it."""
    return not _HELPERS.isdisjoint(tag.lower() for tag in tags)


def judged(hw: hardware.Hardware, size: int, **model: Any) -> dict[str, str]:
    """`hardware.verdict` for one of these files, with the context that Magnitude would give it."""
    context = min(model.pop("context", LEAST_CONTEXT), LEAST_CONTEXT)
    return hardware.verdict(hw, size, context=context, **model)


def _measured(repo: str) -> dict[str, Any]:
    name = re.sub(r"-(?:gguf|magnitude)$", "", repo.partition("/")[2].lower())
    return _MEASURED.get(name, {})


def reasons(repo: str, file: dict, hw: hardware.Hardware, helper: bool, **model: Any) -> list[dict]:
    """Why somebody would take *file* of *repo* on this computer, the strongest first.

    Each is `{"kind", "title", "text"}`. *model* is what else `hardware.verdict` wants to know.
    """
    measured, label, size = _measured(repo), str(file.get("label") or ""), int(file["size"] or 0)
    usual = measured.get("usual") or {}
    asked = {**model, "context": min(model.get("context", LEAST_CONTEXT), LEAST_CONTEXT)}
    told = []
    if hardware.in_graphics_memory(hw, size, **asked):
        card = "your computer’s graphics memory" if hw.unified else "your graphics card"
        text = f"All {size / 1e9:.1f} GB of {label} run there, the quickest place for a model."
        if usual and not hardware.in_graphics_memory(hw, usual["size"], **asked):
            text = (
                f"{label} takes {size / 1e9:.1f} GB. {usual['name']} takes "
                f"{usual['size'] / 1e9:.1f} GB, so part of it runs outside, which is much slower."
            )
        told.append({"kind": "fits", "title": f"Fits {card}", "text": text})
    if helper:
        text = (
            "Magnitude adds a small second model that suggests the next few words, and this one "
            "only checks them. That is quicker at the same quality, where there is room for both."
        )
        told.append({"kind": "helper", "title": "A helper guesses ahead", "text": text})
    same = measured.get("same", {}).get(label)
    if same:
        text = (
            f"In Magnitude’s own test, {label} picked the same next word as the full-size model "
            f"{same:.0f}% of the time."
        )
        if usual:
            text += f" {usual['name']} managed {usual['same']:.0f}%."
        better = usual and same > usual["same"]
        title = "Closer to the original" if better else "How close to the original"
        told.append({"kind": "quality", "title": title, "text": text})
    return told
