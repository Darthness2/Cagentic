"""Paired devices: one token per device, so one device can be removed.

Pairing used to hand every device the gateway's own token, pinned in
config.json and valid forever. Losing a phone meant hand-editing config to
lock it out, and doing that locked out every other device and the terminal's
`/token` along with it (Dec 2026 checklist audit, gap 4).

Now a successful pairing mints a token for that device alone. Only its SHA-256
is stored, in SQLite under the `gateway_devices` namespace, so the database
can't be read back into working credentials. The gateway keeps the hashes in
memory and checks a presented token against them on each request; removing a
device deletes its record and it is refused from the next request on.

The trade: a token is checked against every paired device's hash. That is a
handful of constant-time compares for a person's own phones, and keeps lookup
free of anything an attacker could time.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time

from . import storage

NAMESPACE = "gateway_devices"
MAX_NAME = 60

_lock = threading.Lock()
# device id -> sha256 hex of its token, per database file: the config folder can
# move (XDG_CONFIG_HOME), and a cache from another folder would be someone
# else's devices.
_hashes: dict[str, dict[str, str]] = {}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _clean_name(name: object) -> str:
    text = " ".join(str(name or "").split())[:MAX_NAME]
    return text or "Device"


def _load() -> dict[str, str]:
    key = str(storage.database_path())
    if key not in _hashes:
        loaded: dict[str, str] = {}
        for value in storage.list_values(NAMESPACE):
            if isinstance(value, dict) and value.get("id") and value.get("token_sha256"):
                loaded[str(value["id"])] = str(value["token_sha256"])
        _hashes[key] = loaded
    return _hashes[key]


def forget_cache() -> None:
    """Drop the in-memory hashes after the store was erased underneath them."""
    with _lock:
        _hashes.clear()


def pair(name: object = "") -> tuple[str, dict]:
    """Register a new device. Returns (token, public record)."""
    token = secrets.token_urlsafe(32)
    device_id = secrets.token_hex(8)
    digest = _digest(token)
    record = {
        "id": device_id,
        "name": _clean_name(name),
        "paired_at": time.time(),
        "token_sha256": digest,
    }
    with _lock:
        storage.put(NAMESPACE, device_id, record)
        _load()[device_id] = digest
    return token, public(record)


def public(record: dict) -> dict:
    """A record without its hash, for the settings page."""
    return {
        "id": str(record.get("id") or ""),
        "name": _clean_name(record.get("name")),
        "paired_at": float(record.get("paired_at") or 0),
    }


def list_devices() -> list[dict]:
    out = [public(v) for v in storage.list_values(NAMESPACE) if isinstance(v, dict) and v.get("id")]
    out.sort(key=lambda d: d["paired_at"], reverse=True)
    return out


def remove(device_id: str) -> bool:
    device_id = str(device_id or "")
    with _lock:
        removed = storage.delete(NAMESPACE, device_id)
        _load().pop(device_id, None)
    return removed


def remove_all() -> int:
    with _lock:
        ids = list(_load())
        for device_id in ids:
            storage.delete(NAMESPACE, device_id)
        _load().clear()
    return len(ids)


def token_is_paired(token: str) -> bool:
    """Whether `token` belongs to a device that is still paired."""
    if not token:
        return False
    supplied = _digest(str(token))
    with _lock:
        hashes = list(_load().values())
    matched = False
    for stored in hashes:
        # No early exit: every hash is compared, so timing says nothing about
        # which device, if any, a token is close to.
        if hmac.compare_digest(supplied, stored):
            matched = True
    return matched
