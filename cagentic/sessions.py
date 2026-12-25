"""Saved conversation sessions on disk.

Each session is JSON at ~/.config/cagentic/sessions/<id>.json with:
    {id, title, model, project, created_at, updated_at, messages: [...]}

The copy in state.sqlite3 is the one that is read; the file is there for an older version.

The app, the terminal and a second window can all have the same chat open, each with its own copy
in memory. So nothing here may assume that its copy is the latest: `save` compares what is stored
with what this copy was read from, and joins the two when somebody else has written in between.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from . import reasoning, storage
from .config import config_dir
from .fmt import fmt_ago

logger = logging.getLogger(__name__)

# Serializes concurrent saves (gateway thread + REPL autosave) so the
# write-temp-then-replace dance can't interleave and corrupt a session file.
_SAVE_LOCK = threading.Lock()

# Kept with a session in memory, never stored: the text it was read from or last saved as. It
# tells a save whether anyone else has written the chat since, and what they started from.
_BASE = "_stored"


def sessions_dir() -> Path:
    d = config_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(session_id: str) -> Path:
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
        raise ValueError("invalid session id")
    return sessions_dir() / f"{session_id}.json"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def make(
    model: str,
    title: str | None = None,
    project_id: str | None = None,
    project: dict | None = None,
) -> dict[str, Any]:
    now = int(time.time())
    return {
        "id": new_id(),
        "title": title or "untitled",
        "model": model,
        "project_id": project_id or "",
        "project": project,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def derive_title(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            # Content may be a list (tool/assistant payloads), not a str —
            # coerce so re.sub / slicing don't blow up.
            raw = m.get("content")
            text = ("" if raw is None else str(raw)).strip()
            text = re.sub(r"\s+", " ", text)
            return text[:60] if text else "untitled"
    return "untitled"


def save(session: dict, *, touch: bool = True) -> Path:
    """Store a chat, together with whatever somebody else added to it in the meantime.

    `session` is left holding what was stored, so a caller that keeps the messages elsewhere (the
    engine) must take them back from it.

    `touch=False` is for changes that aren't conversation, like a new name: the list is ordered
    and grouped by when something was last said, and renaming an old chat moved it to today.
    """
    # Sub-second precision: `list_all` orders by this, and whole seconds made
    # two saves in the same second tie — which left `--continue` picking an
    # arbitrary one of them rather than the newest. Older int values still
    # compare correctly against floats.
    if touch or not session.get("updated_at"):
        session["updated_at"] = time.time()
    if session.get("title") in (None, "", "untitled"):
        session["title"] = derive_title(session.get("messages") or [])
    p = _path(session["id"])
    written: list[dict] = []
    rows: list[tuple[str, str, float]] = []

    def change(stored: str | None) -> list[tuple[str, str, float]]:
        base = session.get(_BASE)
        if stored is not None and base is not None and stored != base:
            theirs, before = _read(session["id"], stored), _read(session["id"], base)
            if theirs is not None and before is not None:
                beside = _join(session, before, theirs)
                if beside is not None:
                    written.append(beside)
        written.append(session)
        rows.extend((s["id"], _dump(s), _as_time(s.get("updated_at"))) for s in written)
        return rows

    with _SAVE_LOCK:
        # The database first: it is the copy that is read. The file used to come first, so when
        # another program held that open for a moment (a virus scanner, on Windows) the save
        # failed there and the reply was in neither.
        storage.edit("sessions", session["id"], change)
        session[_BASE] = rows[-1][1]
        for item in written:
            _write_file(_path(item["id"]), item)
    return p


def _dump(session: dict) -> str:
    kept = {k: v for k, v in session.items() if k != _BASE}
    text = json.dumps(kept, ensure_ascii=False, default=str)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # Half of an emoji, from a paste or a stream cut in the middle of one. SQLite refuses it,
        # and then nothing said in that chat was saved again.
        text = json.dumps(kept, default=str)
    return text


def _write_file(p: Path, session: dict) -> None:
    data = json.dumps({k: v for k, v in session.items() if k != _BASE}, indent=2, default=str)
    # Unique temp name so concurrent savers can't clobber each other's temp file or race the
    # replace. Session files don't hold secrets, so the default temp perms are fine; the atomic
    # replace is what matters.
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.stem}.", suffix=".tmp")
    except OSError:
        logger.warning("session file not written: %s", p, exc_info=True)
        return
    try:
        # fchmod is POSIX-only; on Windows it raises AttributeError (not
        # OSError), which the handler below wouldn't catch — leaking the fd
        # and temp file. Session files hold no secrets anyway.
        if hasattr(os, "fchmod"):
            os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
    except OSError:
        logger.warning("session file not written: %s", p, exc_info=True)
        try:
            os.unlink(tmp_name)
        except OSError:
            logger.warning("could not clean up temp file %s", tmp_name, exc_info=True)


def _join(ours: dict, before: dict, theirs: dict) -> dict | None:
    """Bring into `ours` what somebody else saved in this chat since we read it as `before`.

    Two copies of a chat used to be written over each other whole: a reply from the terminal, or
    from a second window, was gone as soon as the app saved its older copy.

    Returns a second chat to keep beside this one in the case that can't be joined: both went on
    and one of them also rewrote what the other built on (an edited message, a compaction).
    """
    for key in theirs.keys() - {"id", "messages", "updated_at", _BASE}:
        if ours.get(key) == before.get(key):
            ours[key] = theirs[key]
    mine, old, other = (said(s.get("messages") or []) for s in (ours, before, theirs))
    if other in (old, mine):
        return None
    messages, their_messages = list(ours.get("messages") or []), theirs["messages"]
    ours["updated_at"] = max(_as_time(ours.get("updated_at")), theirs["updated_at"])
    if mine == old:
        ours["messages"] = their_messages
        return None
    if mine[: len(old)] == old and other[: len(old)] == old:
        # Both only added. What they agree on is there once: a question stored while its reply
        # was still being written must not come back beside itself.
        agreed = len(old)
        while agreed < min(len(mine), len(other)) and mine[agreed] == other[agreed]:
            agreed += 1
        added, theirs_added = messages[agreed:], their_messages[agreed:]
        # Whichever carries on with the message that is already there belongs right behind it: a
        # tool result, or a reply that was still being written when the other one was stored.
        ours_first = bool(added) and added[0].get("role") != "user"
        tail = added + theirs_added if ours_first else theirs_added + added
        ours["messages"] = their_messages[:agreed] + tail
        return None
    beside = {k: v for k, v in theirs.items() if k != _BASE}
    beside.update(id=new_id(), title=f"{theirs['title']} (other version)")
    return beside


def said(messages: list[dict]) -> list[str]:
    """What was said in a chat, to tell whether two copies of it say the same."""
    return [_key(m) for m in messages]


def _key(message: dict) -> str:
    """What makes two messages the same one. Reasoning is left out: chats saved before it had its
    own field are changed when they are read, and that isn't somebody else's edit."""
    content = message.get("content")
    if message.get("role") == "assistant" and isinstance(content, str):
        content = reasoning.answer_of(content)
    kept = (message.get("role"), content, message.get("tool_calls") or None, message.get("name"))
    return json.dumps(kept, sort_keys=True, default=str)


def _as_time(value: object) -> float:
    try:
        return float(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _read(session_id: str, stored: str) -> dict | None:
    """A stored chat with every field in the shape the rest of the app relies on.

    One record that wasn't (`"messages": null`, from a file edited by hand or written by another
    version) made the list raise, and the app can't open without the list.
    """
    try:
        data = json.loads(stored)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or session_id)
    title = data.get("title")
    data["title"] = title if isinstance(title, str) and title.strip() else "untitled"
    messages = data.get("messages")
    data["messages"] = [
        {**m, "content": _flat(m["content"])} if isinstance(m.get("content"), list) else m
        for m in (messages if isinstance(messages, list) else [])
        if isinstance(m, dict)
    ]
    if not isinstance(data.get("updated_at"), (int, float)):
        data["updated_at"] = _as_time(data.get("updated_at"))
    data.setdefault("project", None)
    data[_BASE] = stored
    return data


def _flat(parts: list) -> str:
    """The text of a message stored as a list of parts, the way the cloud APIs shape it."""
    texts = [p.get("text") if isinstance(p, dict) else p for p in parts]
    return "\n".join(t for t in texts if isinstance(t, str))


def load(session_id: str) -> dict | None:
    try:
        p = _path(session_id)
    except ValueError:
        return None
    storage.migrate_json_files("sessions", sessions_dir().glob("*.json"))
    stored = storage.text("sessions", session_id)
    session = _read(session_id, stored) if stored is not None else None
    if session is not None:
        return session
    try:
        session = _read(session_id, p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None
    if session is not None:
        # Read from the file, so compare the next save with what the database has, if anything.
        session[_BASE] = stored
    return session


def newer(session: dict) -> dict | None:
    """The stored copy of this chat, if somebody else has saved it since we read or saved it."""
    stored = storage.text("sessions", str(session.get("id") or ""))
    if stored is None or stored == session.get(_BASE):
        return None
    return _read(session["id"], stored)


def delete(session_id: str) -> bool:
    try:
        p = _path(session_id)
    except ValueError:
        return False
    # The file first: were it left behind (Windows won't delete one that is open elsewhere), the
    # next start would import it again and the deleted chat would be back.
    existed = p.exists()
    p.unlink(missing_ok=True)
    return storage.delete("sessions", session_id) or existed


def list_all() -> list[dict]:
    storage.migrate_json_files("sessions", sessions_dir().glob("*.json"))
    out = []
    for key, stored in storage.texts("sessions"):
        data = _read(key, stored)
        if data is None:
            continue
        out.append(
            {
                "id": data["id"],
                "title": data["title"],
                "model": data.get("model", "?"),
                "project_id": data.get("project_id", ""),
                "project": data.get("project"),
                "updated_at": data["updated_at"],
                "turns": sum(1 for m in data["messages"] if m.get("role") == "user"),
            }
        )
    out.sort(key=lambda s: s["updated_at"], reverse=True)
    return out


def search(query: str, limit: int = 50) -> list[dict]:
    storage.migrate_json_files("sessions", sessions_dir().glob("*.json"))
    found = []
    for data in storage.search_values("sessions", query, limit):
        if isinstance(data, dict):
            found.append(data)
    return found


def fmt_time(ts: int) -> str:
    """Relative time for the /sessions table. Kept as the module's own name
    since callers import it from here; the ladder itself lives in storage."""
    return fmt_ago(ts)
