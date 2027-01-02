"""A certificate of this computer's own, so that the iPhone app can talk to it encrypted.

Inside a home network nobody hands out certificates, and the standard library can use one but not
make one. What is needed is small: one key on the curve P-256, which every iPhone takes, and one
certificate that it signs itself. That is written out here rather than taken from `cryptography`,
which would be a fifth dependency, and a compiled one.

Nobody vouches for such a certificate, and nothing relies on that. The phone gets its fingerprint
with the QR code, read off this computer's own screen, and from then on talks to this certificate
and to no other. So its name and dates say nothing, and it is made once and kept: a new one would
shut out every phone that is paired.

The arithmetic takes no care to hide how long it takes. It runs twice, when the certificate is made,
with nobody there to measure it; the connections are OpenSSL's work.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import time
from pathlib import Path

_P = 2**256 - 2**224 + 2**192 + 2**96 - 1
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)
_Point = tuple[int, int]


def _add(p: _Point | None, q: _Point | None) -> _Point | None:
    if p is None or q is None:
        return q if p is None else p
    if p[0] == q[0]:
        if (p[1] + q[1]) % _P == 0:
            return None
        slope = (3 * p[0] * p[0] - 3) * pow(2 * p[1], -1, _P)
    else:
        slope = (q[1] - p[1]) * pow(q[0] - p[0], -1, _P)
    x = (slope * slope - p[0] - q[0]) % _P
    return x, (slope * (p[0] - x) - p[1]) % _P


def _times(k: int, p: _Point | None) -> _Point:
    total: _Point | None = None
    while k:
        if k & 1:
            total = _add(total, p)
        p, k = _add(p, p), k >> 1
    assert total is not None  # k is between 1 and _N - 1
    return total


def _sign(key: int, message: bytes) -> tuple[int, int]:
    digest = int.from_bytes(hashlib.sha256(message).digest(), "big")
    while True:
        nonce = secrets.randbelow(_N - 1) + 1
        r = _times(nonce, _G)[0] % _N
        s = pow(nonce, -1, _N) * (digest + r * key) % _N
        if r and s:
            return r, s


# -- how it is written down (DER) ----------------------------------------------


def _der(tag: int, *parts: bytes) -> bytes:
    body = b"".join(parts)
    size = len(body)
    if size < 128:
        return bytes((tag, size)) + body
    length = size.to_bytes((size.bit_length() + 7) // 8, "big")
    return bytes((tag, 128 | len(length))) + length + body


def _int(value: int) -> bytes:
    return _der(2, value.to_bytes(value.bit_length() // 8 + 1, "big"))


def _bits(body: bytes) -> bytes:
    return _der(3, b"\0", body)


_SEQ, _SET, _OID = 0x30, 0x31, 6
_P256 = _der(_OID, bytes.fromhex("2a8648ce3d030107"))
_EC_KEY = _der(_SEQ, _der(_OID, bytes.fromhex("2a8648ce3d0201")), _P256)
_ECDSA_SHA256 = _der(_SEQ, _der(_OID, bytes.fromhex("2a8648ce3d040302")))


def _pem(what: str, der: bytes) -> str:
    text = base64.encodebytes(der).decode("ascii").replace("\n", "")
    lines = "\n".join(text[i : i + 64] for i in range(0, len(text), 64))
    return f"-----BEGIN {what}-----\n{lines}\n-----END {what}-----\n"


def make(name: str = "Cagentic") -> tuple[str, str]:
    """A new key and its certificate, both as PEM."""
    key = secrets.randbelow(_N - 1) + 1
    x, y = _times(key, _G)
    point = b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")

    who = _der(_SEQ, _der(_SET, _der(_SEQ, _der(_OID, b"\x55\x04\x03"), _der(12, name.encode()))))
    # From yesterday on, for a clock that is a little off, to the end of what fits this format.
    begins = time.strftime("%y%m%d%H%M%SZ", time.gmtime(time.time() - 86400)).encode()
    dates = _der(_SEQ, _der(0x17, begins), _der(0x17, b"491231235959Z"))
    alt = _der(_SEQ, _der(0x82, b"cagentic.local"))
    alternative = _der(_SEQ, _der(_OID, b"\x55\x1d\x11"), _der(4, alt))
    told = _der(
        _SEQ,
        _der(0xA0, _int(2)),
        _int(secrets.randbits(120) | 1),
        _ECDSA_SHA256,
        who,
        dates,
        who,
        _der(_SEQ, _EC_KEY, _bits(point)),
        _der(0xA3, _der(_SEQ, alternative)),
    )
    signature = _der(_SEQ, *map(_int, _sign(key, told)))
    certificate = _der(_SEQ, told, _ECDSA_SHA256, _bits(signature))
    private = _der(
        _SEQ, _int(1), _der(4, key.to_bytes(32, "big")), _der(0xA0, _P256), _der(0xA1, _bits(point))
    )
    return _pem("EC PRIVATE KEY", private), _pem("CERTIFICATE", certificate)


def fingerprint(pem: str) -> bytes:
    """SHA-256 of the certificate in *pem*, which is what a phone knows this computer by."""
    body = pem.split("-----BEGIN CERTIFICATE-----")[1].split("-----END CERTIFICATE-----")[0]
    return hashlib.sha256(base64.b64decode("".join(body.split()))).digest()


def kept(path: Path) -> bytes:
    """The fingerprint of the certificate in *path*, with its key. Makes both when there are none."""
    import ssl

    try:
        pem = path.read_text("ascii")
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(path)
        return fingerprint(pem)
    except (OSError, ValueError, IndexError):  # none yet, or a file that was cut off
        pass
    pem = "".join(make())
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_suffix(".new")
    fresh.unlink(missing_ok=True)
    # Nobody else's to read from its first moment on.
    with os.fdopen(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        out.write(pem)
    os.replace(fresh, path)
    return fingerprint(pem)
