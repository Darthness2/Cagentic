"""Voice chat with the real files on a real computer: download them, speak, hear it, remove them.

    python -u tests/real/voice.py

The suite has stand-ins for both. They can't show that the libraries load on this system, that our
idea of their structures is the same as theirs, or that the files can be deleted once it is over
(Windows keeps one that is still open). Downloads 830 MB into a folder of its own.
"""

from __future__ import annotations

import array
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SAYINGS = [
    ("What is the weather like today?", "Ada", "en", {"weather", "today"}),
    ("Remind me to call my mother tomorrow.", "Felix", "en", {"remind", "mother", "tomorrow"}),
    ("Stop.", "Hugo", "en", {"stop"}),
    ("Wie wird das Wetter morgen in Berlin?", "Clara", "de", {"wetter", "morgen", "berlin"}),
]


def check(what: str, true: bool) -> None:
    if not true:
        raise SystemExit(f"FAILED: {what}")
    print(f"  ok: {what}", flush=True)


def main() -> int:
    from cagentic import voice, voice_files
    from cagentic.voice_worker import RATE

    print("Downloading", flush=True)
    talk, began = voice.Voice(), time.monotonic()
    talk.files.start()
    while talk.files.running():
        time.sleep(1)
    status = talk.status()
    print(f"  {status['size']} in {time.monotonic() - began:.0f} s", flush=True)
    check(f"it is there {status['problem']}", status["installed"])

    print("Talking", flush=True)
    began = time.monotonic()
    talk.start("page")
    print(f"  ready after {time.monotonic() - began:.1f} s", flush=True)
    for text, who, lang, expected in SAYINGS:
        began = time.monotonic()
        rate, samples = talk.say(text, who, 1.0, lang)
        made = time.monotonic() - began
        sound = array.array("f", samples)
        slow = array.array(
            "f", (sound[int(i * rate / RATE)] for i in range(len(sound) * RATE // rate))
        )
        stream = bytes(RATE * 4) + slow.tobytes() + bytes(RATE * 4 * 2)
        said, longest = [], 0.0
        for at in range(0, len(stream), 1536 * 4):
            began = time.monotonic()
            heard = talk.hear("page", stream[at : at + 1536 * 4])
            longest = max(longest, time.monotonic() - began)
            said += [heard["said"]] if "said" in heard else []
        seconds = len(sound) / rate
        print(
            f"  {seconds:.1f} s spoken in {made:.2f} s, understood in {longest:.2f} s", flush=True
        )
        words = set(re.findall(r"\w+", " ".join(said).lower()))
        check(f"{text!r} was heard as {said}", len(said) == 1 and expected <= words)

    print("Ending", flush=True)
    talk.stop("page")
    talk.remove()
    check("nothing is left on the disk", not voice_files.folder().exists())
    talk.close()
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as own:
        os.environ["XDG_CONFIG_HOME"] = own
        sys.exit(main())
