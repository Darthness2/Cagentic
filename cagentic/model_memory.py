"""Loading models into memory and freeing them on request, for the gateway's UI.

Ollama loads a model on the first message and frees it a while after the last
one (`ollama.keep_alive`). That is fine until someone wants the graphics card
back for a game, or doesn't want to wait on their first message, and until
Dec 2026 the app could neither do it nor show it (Mete asked for both).

A load can take minutes, so it runs on a daemon thread and the page polls
`status()`, the same shape as downloads in `model_hub.PullManager`: a load
outlives the menu that started it. What is in memory is always Ollama's own
answer (`/api/ps`), never a guess kept here, because Ollama evicts models by
itself. Only the in-between states live in this file: `loading`, `unloading`,
and an `error` kept briefly so that every client polling gets to see it.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from .hang_up import Call
from .ollama_client import OllamaError, OllamaUnreachableError, _is_apple_silicon

_log = logging.getLogger(__name__)

# Ollama needs a few seconds to hand graphics memory back, and waits for a reply
# in progress. Past this, a model still listed was loaded again by a new message.
UNLOAD_GRACE = 20.0
ERROR_TTL = 60.0
# keep_alive -1 comes back as an expiry centuries away: that is "stays loaded".
_FOREVER = 365 * 24 * 3600


def model_key(name: str) -> str:
    """One key per model: `/api/ps` says `qwen3:latest` where a person says `qwen3`."""
    return (name or "").strip().lower().removesuffix(":latest")


def _expires_in(raw: Any) -> int | None:
    # Go writes up to nine fraction digits, and Python 3.10 reads only three or six.
    text = re.sub(r"\.\d+", "", str(raw)).replace("Z", "+00:00")
    try:
        when = datetime.fromisoformat(text)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        left = (when - datetime.now(timezone.utc)).total_seconds()
    except (ValueError, OverflowError):
        return None
    return None if left > _FOREVER else max(0, int(left))


class ModelMemory:
    """Loads, unloads and reports on Ollama's models. *client* is asked for on every
    use, so a changed address or context length applies to the next load. *make_room* runs
    before each load, to free what the other local engine holds."""

    def __init__(self, client: Callable[[], Any], make_room: Callable[[], None] | None = None):
        self._client = client
        self._make_room = make_room
        self._lock = threading.Lock()
        self._ops: dict[str, dict] = {}

    def load(self, model: str) -> None:
        key = model_key(model)
        with self._lock:
            op = self._ops.get(key)
            if op and op["state"] == "loading":
                return
            op = {"model": model, "state": "loading", "call": Call(), "since": time.monotonic()}
            self._ops[key] = op
        threading.Thread(
            target=self._load, args=(key, op), name="cagentic-model-load", daemon=True
        ).start()

    def _load(self, key: str, op: dict) -> None:
        error = ""
        try:
            if self._make_room is not None:
                self._make_room()
            if not op["call"].ended:
                self._client().load(op["model"], op["call"])
        except OllamaUnreachableError:
            error = "Ollama isn't running. Start it, then try again."
        except (OllamaError, RuntimeError, OSError) as exc:
            error = str(exc)
        except Exception:
            _log.exception("loading a model failed")
            error = "The model could not be loaded."
        with self._lock:
            current = self._ops.get(key)
            if current is op:
                if error:
                    op.update(state="error", error=error, since=time.monotonic())
                else:
                    del self._ops[key]
                return
        if current is None and not error:
            # Cancelled in the moment between Ollama being done and its answer reaching us.
            try:
                self._client().unload(op["model"])
            except (OllamaError, RuntimeError, OSError):
                _log.warning("unloading after a cancelled load failed", exc_info=True)

    def unload(self, model: str) -> None:
        """Free *model*, or stop loading it. Raises OllamaError when Ollama didn't take the
        request."""
        key = model_key(model)
        with self._lock:
            op = self._ops.get(key)
            if op and op["state"] == "loading":
                # Ollama frees nothing that is still on its way in: its answer is "done", and the
                # model comes in all the same. Hanging up on the load is what makes it stop.
                del self._ops[key]
                op["call"].hang_up()
                return
        if not self._client().unload(model):
            raise OllamaError("Ollama didn't unload the model. Check that it is running.")
        with self._lock:
            self._ops[key] = {
                "model": model,
                "state": "unloading",
                "since": time.monotonic(),
            }

    def free(self, model: str, timeout: float = UNLOAD_GRACE) -> None:
        """Get *model* out of memory and wait until it is, before its files are deleted.
        Best-effort: whatever is still in the way, the delete itself reports."""
        key = model_key(model)
        deadline = time.monotonic() + timeout
        asked = False
        while any(model_key(row["name"]) == key for row in self.status()["models"]):
            if time.monotonic() >= deadline:
                return
            if not asked:
                try:
                    self.unload(model)
                except (OllamaError, RuntimeError, OSError):
                    return
                asked = True
            time.sleep(0.25)

    def unload_all(self) -> None:
        failed: OllamaError | None = None
        for row in self.status()["models"]:
            if row["state"] not in ("loaded", "loading"):
                continue
            try:
                self.unload(row["name"])
            except OllamaError as exc:
                failed = exc
        if failed:
            raise failed

    def status(self) -> dict:
        """Every model in memory or on its way in or out. Never raises."""
        available = True
        try:
            resident = self._client().loaded_models(strict=True)
        except (OllamaError, RuntimeError, OSError):
            available, resident = False, []
        now = time.monotonic()
        rows: dict[str, dict] = {}
        for m in resident:
            name = str(m.get("name") or m.get("model") or "")
            size, vram = int(m.get("size") or 0), int(m.get("size_vram") or 0)
            rows[model_key(name)] = {
                "name": name,
                "state": "loaded",
                "size": size,
                "vram": vram,
                "cpu_percent": round(max(0, size - vram) / size * 100) if size else 0,
                "context": int(m.get("context_length") or 0),
                "expires_in": _expires_in(m.get("expires_at")),
                "error": "",
            }
        with self._lock:
            for key, op in list(self._ops.items()):
                age = now - op["since"]
                if (op["state"] == "unloading" and (key not in rows or age > UNLOAD_GRACE)) or (
                    op["state"] == "error" and (key in rows or age > ERROR_TTL)
                ):
                    del self._ops[key]
                    continue
                row = rows.setdefault(
                    key,
                    {
                        "name": op["model"],
                        "size": 0,
                        "vram": 0,
                        "cpu_percent": 0,
                        "context": 0,
                        "expires_in": None,
                    },
                )
                row["state"], row["error"] = op["state"], op.get("error", "")
        return {
            "available": available,
            # Apple silicon has one memory for everything, so a "processor share" means nothing.
            "unified": _is_apple_silicon(),
            "total": sum(r["size"] for r in rows.values()),
            "models": list(rows.values()),
        }
