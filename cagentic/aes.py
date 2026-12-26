"""AES in plain Python, to read PDFs with.

A PDF that anybody may open but not change (a bank statement, a ticket) is encrypted, with a key made
from the file itself. pypdf reads those only with another package beside it, which Cagentic doesn't
ship, so a statement couldn't be added to a chat. This does about a megabyte a second, enough for the
text of a PDF. How long it takes tells about the key, so keep nothing secret with it.

`CryptAES` and the three functions stand in for those in `pypdf._encryption`, by the same names.
"""

from __future__ import annotations

import struct
from functools import lru_cache

_Words = tuple[int, ...]  # four of them: a block, or the key of a round


def _times(a: int, b: int) -> int:
    """The product of two bytes in the field that AES counts in."""
    out = 0
    while b:
        out ^= a if b & 1 else 0
        a = (a << 1) ^ (0x11B if a & 0x80 else 0)
        b >>= 1
    return out


def _boxes() -> tuple[bytes, bytes]:
    box, back, p, q = bytearray(256), bytearray(256), 1, 1
    box[0] = 0x63
    for _ in range(255):
        p, q = _times(p, 3), _times(q, 0xF6)  # which undoes the 3: q stays the inverse of p
        x = q | q << 8
        box[p] = (q ^ x >> 7 ^ x >> 6 ^ x >> 5 ^ x >> 4) & 0xFF ^ 0x63
    for i, x in enumerate(box):
        back[x] = i
    return bytes(box), bytes(back)


def _mixed(box: bytes, factors: tuple[int, int, int, int]) -> list[list[int]]:
    """For each byte of a column, what the box and the mixing of the column make of its values."""
    words = [int.from_bytes(bytes(_times(x, f) for f in factors), "big") for x in box]
    return [[(w >> n | w << 32 - n) & 0xFFFFFFFF for w in words] for n in (0, 8, 16, 24)]


_BOX, _BACK = _boxes()
_TO, _FROM = _mixed(_BOX, (2, 1, 1, 3)), _mixed(_BACK, (14, 9, 13, 11))


@lru_cache(maxsize=8)
def _keys(key: bytes, back: bool) -> list[_Words]:
    """The keys of the rounds, in the order in which they are used."""
    n, rcon = len(key) // 4, 1
    words = list(struct.unpack(f">{n}I", key))
    for i in range(n, 4 * (n + 7)):
        w = words[-1]
        if i % n == 0:
            w = (w << 8 | w >> 24) & 0xFFFFFFFF
        if i % n == 0 or (n > 6 and i % n == 4):
            w = int.from_bytes(w.to_bytes(4, "big").translate(_BOX), "big")
        if i % n == 0:
            w ^= rcon << 24
            rcon = _times(rcon, 2)
        words.append(words[i - n] ^ w)
    if back:
        a, b, c, d = _FROM
        words[4:-4] = [
            a[_BOX[w >> 24]] ^ b[_BOX[w >> 16 & 255]] ^ c[_BOX[w >> 8 & 255]] ^ d[_BOX[w & 255]]
            for w in words[4:-4]
        ]
    rounds = [tuple(words[i : i + 4]) for i in range(0, len(words), 4)]
    return [_turned(r) for r in reversed(rounds)] if back else rounds


def _turned(words: _Words) -> _Words:
    """Decrypting shifts the rows the other way, which is the same with two columns swapped."""
    return words[0], words[3], words[2], words[1]


def _blocks(key: bytes, data: bytes, iv: bytes, back: bool) -> bytes:
    """`data` block by block, each mixed with the one before it, as CBC does. The first has `iv`."""
    (first, *inner, last), box = _keys(key, back), _BACK if back else _BOX
    a, b, c, d = _FROM if back else _TO
    before: _Words = struct.unpack(">4I", iv)
    words, out = struct.unpack(f">{len(data) // 4}I", data), list[int]()
    for at in range(0, len(words), 4):
        block = words[at : at + 4]
        start = _turned(block) if back else [w ^ m for w, m in zip(block, before)]
        p, q, r, s = (w ^ k for w, k in zip(start, first))
        for i, j, k, m in inner:
            p, q, r, s = (
                a[p >> 24] ^ b[q >> 16 & 255] ^ c[r >> 8 & 255] ^ d[s & 255] ^ i,
                a[q >> 24] ^ b[r >> 16 & 255] ^ c[s >> 8 & 255] ^ d[p & 255] ^ j,
                a[r >> 24] ^ b[s >> 16 & 255] ^ c[p >> 8 & 255] ^ d[q & 255] ^ k,
                a[s >> 24] ^ b[p >> 16 & 255] ^ c[q >> 8 & 255] ^ d[r & 255] ^ m,
            )
        done = tuple(
            (box[w >> 24] << 24 | box[x >> 16 & 255] << 16 | box[y >> 8 & 255] << 8 | box[z & 255])
            ^ key_word
            for w, x, y, z, key_word in zip(
                (p, q, r, s), (q, r, s, p), (r, s, p, q), (s, p, q, r), last
            )
        )
        if back:
            done = tuple(w ^ m for w, m in zip(_turned(done), before))
        out += done
        before = block if back else done
    return struct.pack(f">{len(out)}I", *out)


def aes_cbc_encrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    return _blocks(key, data, iv, back=False)


def aes_cbc_decrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    return _blocks(key, data, iv, back=True)


def aes_ecb_decrypt(key: bytes, data: bytes) -> bytes:
    return b"".join(
        _blocks(key, data[i : i + 16], bytes(16), True) for i in range(0, len(data), 16)
    )


class CryptAES:
    """The text and the streams of a PDF: 16 bytes to begin with, then CBC, filled up to a block."""

    def __init__(self, key: bytes) -> None:
        self._key = key

    def decrypt(self, data: bytes, *, strict: bool = True) -> bytes:
        whole = len(data) - len(data) % 16  # what is left of a cut stream is still worth reading
        out = aes_cbc_decrypt(self._key, data[:16], data[16:whole]) if whole > 16 else b""
        return out[: -out[-1]] if out and 0 < out[-1] <= 16 else out
