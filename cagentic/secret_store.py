"""Secrets at rest — sealed to the Windows account with DPAPI.

API keys, the GitHub token and connector passwords used to sit in config.json
and state.sqlite3 as plain text, protected only by file permissions. Any
program running as the user, a backup tool, or a copy of the folder could read
them (Dec 2026 checklist audit, gap 6).

On Windows they are now sealed with DPAPI (CryptProtectData, through ctypes,
so no new dependency): the stored value is ``dpapi:<base64>`` and only this
Windows account on this machine can open it. A copied config folder carries no
usable keys.

The trade, said plainly: DPAPI stops other accounts, other machines and
anything that only reads files; it does not stop a program already running as
the same user, which can ask DPAPI just as Cagentic does. macOS (Keychain) and
Linux (Secret Service) have their own stores, but reaching them without a new
dependency means shelling out per secret; until then those platforms keep
plain values behind 0600 file permissions, as before.

Values written by an older version are plain text and pass through
``unprotect`` unchanged, so nothing has to be migrated up front: each is sealed
the next time it is saved. This module is a leaf — config.py imports it and it
must import nothing from the package.
"""

from __future__ import annotations

import base64
import logging
import sys

_log = logging.getLogger(__name__)

PREFIX = "dpapi:"
# Ties a sealed value to Cagentic: another program calling CryptUnprotectData on
# the blob must also present this, which keeps casual tools from reading it.
_ENTROPY = b"cagentic-secret-store-v1"


def available() -> bool:
    return sys.platform == "win32"


if sys.platform == "win32":  # pragma: no cover - exercised on Windows CI
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    _crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p
    _CRYPTPROTECT_UI_FORBIDDEN = 0x1

    def _blob(data: bytes) -> tuple[_Blob, ctypes.Array]:
        buf = ctypes.create_string_buffer(data, len(data))
        return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    def _take(blob: _Blob) -> bytes:
        try:
            return ctypes.string_at(blob.pbData, blob.cbData)
        finally:
            _kernel32.LocalFree(ctypes.cast(blob.pbData, ctypes.c_void_p))

    def _seal(data: bytes) -> bytes:
        src, _keep = _blob(data)
        ent, _keep2 = _blob(_ENTROPY)
        out = _Blob()
        if not _crypt32.CryptProtectData(
            ctypes.byref(src), None, ctypes.byref(ent), None, None,
            _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out),
        ):  # fmt: skip
            raise OSError(ctypes.get_last_error() or "CryptProtectData failed")
        return _take(out)

    def _open(data: bytes) -> bytes:
        src, _keep = _blob(data)
        ent, _keep2 = _blob(_ENTROPY)
        out = _Blob()
        if not _crypt32.CryptUnprotectData(
            ctypes.byref(src), None, ctypes.byref(ent), None, None,
            _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out),
        ):  # fmt: skip
            raise OSError(ctypes.get_last_error() or "CryptUnprotectData failed")
        return _take(out)

else:

    def _seal(data: bytes) -> bytes:
        raise OSError("DPAPI is Windows-only")

    def _open(data: bytes) -> bytes:
        raise OSError("DPAPI is Windows-only")


def is_sealed(value: object) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def protect(value: object) -> object:
    """Seal a secret string for storage. Anything else is returned unchanged.

    Never raises: if sealing fails the value is stored as before (plain, behind
    file permissions) and the failure is logged, because losing the user's key
    is worse than not encrypting it.
    """
    if not isinstance(value, str) or not value or is_sealed(value) or not available():
        return value
    try:
        return PREFIX + base64.b64encode(_seal(value.encode("utf-8"))).decode("ascii")
    except Exception:
        _log.warning("could not seal a secret; storing it unsealed", exc_info=True)
        return value


def unprotect(value: object) -> object:
    """Open a sealed value. Plain values (older versions, other platforms) pass through.

    A value sealed on another machine or account can't be opened; it comes back
    as "" so the user is asked for the key again rather than sending a blob of
    base64 to a provider as if it were one.
    """
    if not is_sealed(value):
        return value
    assert isinstance(value, str)
    try:
        return _open(base64.b64decode(value[len(PREFIX) :])).decode("utf-8")
    except Exception:
        _log.warning("could not open a sealed secret (copied from another account?)")
        return ""
