"""recordTranscript(): append-only JSONL of every message in a session.

Files live at ~/.config/cagentic/transcripts/<session_id>.jsonl. One JSON
object per line, recorded as soon as a message is finalized so a crash
mid-turn still leaves a usable history.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from ..config import config_dir

logger = logging.getLogger(__name__)


def transcripts_dir() -> Path:
    d = config_dir() / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def transcript_path(session_id: str) -> Path:
    return transcripts_dir() / f"{session_id}.jsonl"


def record(session_id: str, role: str, content: Any, **extra) -> None:
    if not session_id:
        return
    line: dict[str, Any] = {
        "ts": time.time(),
        "role": role,
        "content": content if isinstance(content, str) else str(content),
    }
    line.update(extra)
    p = transcript_path(session_id)
    try:
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("transcript append failed for session %s", session_id, exc_info=True)


def forget(session_id: str) -> None:
    """Remove what was said in one chat, once that chat is deleted.

    Nothing did, so every word of a deleted chat, and every file a tool had read in it, stayed
    in this folder for good.
    """
    try:
        transcript_path(session_id).unlink(missing_ok=True)
    except OSError:
        logger.warning("could not remove the transcript of %s", session_id, exc_info=True)


def forget_all() -> None:
    """Remove every transcript, also of chats that were deleted before `forget` existed."""
    for path in transcripts_dir().glob("*.jsonl"):
        forget(path.stem)
