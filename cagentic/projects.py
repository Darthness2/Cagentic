"""Project folders for grouping conversation sessions.

Each project is JSON at ~/.config/cagentic/projects/<id>.json with:
    {id, name, color, created_at, updated_at, chats: [session_id, ...]}
"""

from __future__ import annotations

import functools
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
from typing import Any, Callable, TypeVar, cast

from . import storage
from .config import _patiently, config_dir

logger = logging.getLogger(__name__)

# Serializes concurrent saves so the write-temp-then-replace dance can't
# interleave and corrupt a project file.
_SAVE_LOCK = threading.Lock()
# Held from reading a project to saving or deleting it. A new name that was still being saved brought
# the project back that had been deleted meanwhile, and of two changes at once one was lost.
_CHANGES = threading.RLock()


_Change = TypeVar("_Change", bound=Callable[..., Any])


def _one_at_a_time(change: _Change) -> _Change:
    @functools.wraps(change)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        with _CHANGES:
            return change(*args, **kwargs)

    return cast(_Change, wrapped)


def projects_dir() -> Path:
    d = config_dir() / "projects"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(project_id: str) -> Path:
    if not isinstance(project_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", project_id):
        raise ValueError("invalid project id")
    return projects_dir() / f"{project_id}.json"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def create(name: str, color: str | None = None) -> dict[str, Any]:
    now = int(time.time())
    proj = {
        "id": new_id(),
        "name": name.strip() or "Untitled Project",
        "color": color or "#858585",
        "system_prompt": "",
        "context": "",
        "created_at": now,
        "updated_at": now,
        "chats": [],
    }
    save(proj)
    return proj


def save(proj: dict) -> Path:
    proj["updated_at"] = int(time.time())
    p = _path(proj["id"])
    d = p.parent
    data = json.dumps(proj, indent=2)
    # Unique temp name + lock so concurrent savers can't clobber each other's
    # temp file or race the replace.
    with _SAVE_LOCK:
        fd, tmp_name = tempfile.mkstemp(dir=str(d), prefix=f".{proj['id']}.", suffix=".tmp")
        try:
            # fchmod is POSIX-only; on Windows it raises AttributeError (not
            # OSError), which the handler below wouldn't catch — leaking the fd
            # and temp file.
            if hasattr(os, "fchmod"):
                os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            _patiently(lambda: os.replace(tmp_name, p))
        except OSError:
            logger.warning("project save failed for %s", p, exc_info=True)
            try:
                os.unlink(tmp_name)
            except OSError:
                logger.warning("could not clean up temp file %s", tmp_name, exc_info=True)
            raise
    storage.put("projects", proj["id"], proj, proj["updated_at"])
    return p


def load(project_id: str) -> dict | None:
    try:
        p = _path(project_id)
    except ValueError:
        return None
    storage.migrate_json_files("projects", projects_dir().glob("*.json"))
    stored = storage.get("projects", project_id)
    if isinstance(stored, dict):
        return stored
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


@_one_at_a_time
def delete(project_id: str) -> bool:
    try:
        p = _path(project_id)
    except ValueError:
        return False
    # The file first, as with a chat: the next start imported one that was left behind.
    existed = p.exists()
    _patiently(lambda: p.unlink(missing_ok=True))
    return storage.delete("projects", project_id) or existed


def list_all() -> list[dict]:
    storage.migrate_json_files("projects", projects_dir().glob("*.json"))
    out = []
    for data in storage.list_values("projects"):
        if not isinstance(data, dict) or not data.get("id"):
            continue
        # `or`, not a default: a null in one record (edited by hand, cut off by a full disk) kept
        # the whole app from opening.
        chats = data.get("chats") or []
        updated_at, created_at = data.get("updated_at"), data.get("created_at")
        out.append(
            {
                "id": data["id"],
                "name": data.get("name") or "Untitled Project",
                "color": data.get("color") or "#858585",
                "system_prompt": data.get("system_prompt") or "",
                "context": data.get("context") or "",
                "updated_at": updated_at if isinstance(updated_at, (int, float)) else 0,
                "created_at": created_at if isinstance(created_at, (int, float)) else 0,
                "chat_count": len(chats),
                "chats": chats,
            }
        )
    out.sort(key=lambda p: p["updated_at"], reverse=True)
    return out


@_one_at_a_time
def add_chat(project_id: str, chat_id: str) -> dict | None:
    proj = load(project_id)
    if proj is None:
        return None
    if chat_id not in (proj.get("chats") or []):
        proj["chats"] = [*(proj.get("chats") or []), chat_id]
        save(proj)
    return proj


@_one_at_a_time
def remove_chat(project_id: str, chat_id: str) -> dict | None:
    proj = load(project_id)
    if proj is None:
        return None
    if chat_id in (proj.get("chats") or []):
        proj["chats"].remove(chat_id)
        save(proj)
    return proj


@_one_at_a_time
def rename(project_id: str, name: str) -> dict | None:
    proj = load(project_id)
    if proj is None:
        return None
    proj["name"] = name.strip() or "Untitled Project"
    save(proj)
    return proj


@_one_at_a_time
def update_config(
    project_id: str, system_prompt: str = "", context: str = "", name: str = ""
) -> dict | None:
    """Save what the project's settings hold. Without a *name* it keeps the one it has."""
    proj = load(project_id)
    if proj is None:
        return None
    if name.strip():
        proj["name"] = name.strip()
    proj["system_prompt"] = system_prompt
    proj["context"] = context
    save(proj)
    return proj
