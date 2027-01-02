"""A QR code, for the one thing Cagentic shows to a camera: how the iPhone app finds this computer.

Written out on the standard library, like the rest of what Cagentic needs in small amounts. It does
bytes at error correction level M in versions 1 to 15, up to 412 bytes, and nothing else.
"""

from __future__ import annotations

from collections.abc import Iterator

# For versions 1 to 15 at level M: error correction bytes of a block, then (blocks, data bytes).
_BLOCKS: tuple[tuple[int, tuple[tuple[int, int], ...]], ...] = (
    (10, ((1, 16),)),
    (16, ((1, 28),)),
    (26, ((1, 44),)),
    (18, ((2, 32),)),
    (24, ((2, 43),)),
    (16, ((4, 27),)),
    (18, ((4, 31),)),
    (22, ((2, 38), (2, 39))),
    (22, ((3, 36), (2, 37))),
    (26, ((4, 43), (1, 44))),
    (30, ((1, 50), (4, 51))),
    (22, ((6, 36), (2, 37))),
    (22, ((8, 37), (1, 38))),
    (24, ((4, 40), (5, 41))),
    (24, ((5, 41), (5, 42))),
)
_ALIGNED: tuple[tuple[int, ...], ...] = (
    (),
    (6, 18),
    (6, 22),
    (6, 26),
    (6, 30),
    (6, 34),
    (6, 22, 38),
    (6, 24, 42),
    (6, 26, 46),
    (6, 28, 50),
    (6, 30, 54),
    (6, 32, 58),
    (6, 34, 62),
    (6, 26, 46, 66),
    (6, 26, 48, 70),
)

_EXP = [1]
for _ in range(510):
    _EXP.append(_EXP[-1] << 1 ^ (0x11D if _EXP[-1] & 128 else 0))
_LOG = {value: power for power, value in enumerate(_EXP[:255])}


def _correction(data: bytes, count: int) -> bytes:
    """*count* Reed-Solomon bytes for *data*."""
    divisor = [1]
    for power in range(count):
        longer = [*divisor, 0]
        for i, value in enumerate(divisor):
            longer[i + 1] ^= _EXP[_LOG[value] + power]
        divisor = longer
    rest = [*data, *bytes(count)]
    for i in range(len(data)):
        if lead := rest[i]:
            for k, value in enumerate(divisor):
                rest[i + k] ^= _EXP[_LOG[value] + _LOG[lead]]
    return bytes(rest[len(data) :])


def _codewords(text: bytes, version: int) -> bytes:
    count, groups = _BLOCKS[version - 1]
    room = sum(blocks * size for blocks, size in groups)
    wide = 8 if version < 10 else 16
    bits = f"0100{len(text):0{wide}b}" + "".join(f"{byte:08b}" for byte in text)
    bits += "0" * min(4, room * 8 - len(bits))
    bits += "0" * (-len(bits) % 8)
    data = bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))
    data += (b"\xec\x11" * room)[: room - len(data)]

    blocks, at = [], 0
    for number, size in groups:
        for _ in range(number):
            blocks.append(data[at : at + size])
            at += size
    extra = [_correction(block, count) for block in blocks]
    longest = max(map(len, blocks))
    mixed = [block[i] for i in range(longest) for block in blocks if i < len(block)]
    return bytes(mixed + [block[i] for i in range(count) for block in extra])


def _with_check(value: int, divisor: int, length: int) -> int:
    """*value* with the *length* check bits that the standard puts behind it."""
    rest = value << length
    while rest.bit_length() > length:
        rest ^= divisor << (rest.bit_length() - length - 1)
    return value << length | rest


_MASKS = (
    lambda r, c: (r + c) % 2,
    lambda r, c: r % 2,
    lambda r, c: c % 3,
    lambda r, c: (r + c) % 3,
    lambda r, c: (r // 2 + c // 3) % 2,
    lambda r, c: r * c % 2 + r * c % 3,
    lambda r, c: (r * c % 2 + r * c % 3) % 2,
    lambda r, c: ((r + c) % 2 + r * c % 3) % 2,
)
_Grid = list[list[int]]


def _frame(version: int) -> tuple[_Grid, list[list[bool]]]:
    """What is the same in every code of this size, and where that is."""
    size = 17 + 4 * version
    grid = [[0] * size for _ in range(size)]
    fixed = [[False] * size for _ in range(size)]

    def put(r: int, c: int, dark: bool | int) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c], fixed[r][c] = int(dark), True

    for i in range(size):
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        for r in range(-1, 8):
            for c in range(-1, 8):
                ring = max(abs(r - 3), abs(c - 3))
                put(top + r, left + c, ring in (0, 1, 3))
    corners = {(6, 6), (6, size - 7), (size - 7, 6)}
    for row in _ALIGNED[version - 1]:
        for column in _ALIGNED[version - 1]:
            if (row, column) not in corners:
                for r in range(-2, 3):
                    for c in range(-2, 3):
                        put(row + r, column + c, max(abs(r), abs(c)) != 1)
    for i in range(8):  # kept free for what says the mask
        for r, c in ((8, i), (i, 8), (8, 8), (8, size - 1 - i), (size - 1 - i, 8)):
            if not fixed[r][c]:
                put(r, c, 0)
    put(size - 8, 8, 1)
    if version >= 7:
        said = _with_check(version, 0x1F25, 12)
        for i in range(18):
            dark = said >> i & 1
            put(i // 3, size - 11 + i % 3, dark)
            put(size - 11 + i % 3, i // 3, dark)
    return grid, fixed


def _path(size: int) -> Iterator[tuple[int, int]]:
    """The order in which the data goes in: two columns at a time, up and down in turn."""
    up = True
    for right in (*range(size - 1, 6, -2), 5, 3, 1):
        for r in range(size - 1, -1, -1) if up else range(size):
            yield r, right
            yield r, right - 1
        up = not up


def _say_mask(grid: _Grid, mask: int) -> None:
    size = len(grid)
    said = _with_check(mask, 0x537, 10) ^ 0x5412  # level M is 00
    for i in range(15):
        dark = said >> i & 1
        grid[i if i < 6 else i + 1 if i < 8 else size - 15 + i][8] = dark
        grid[8][size - 1 - i if i < 8 else 15 - i if i < 9 else 14 - i] = dark


def _ugly(grid: _Grid) -> int:
    """How hard this one is to read for a camera, by the standard's four rules."""
    size, points = len(grid), 0
    lines = ["".join(map(str, row)) for row in grid]
    lines += ["".join(map(str, column)) for column in zip(*grid)]
    for line in lines:
        run = 1
        for a, b in zip(line, line[1:] + "x"):
            if a == b:
                run += 1
                continue
            points += run - 2 if run >= 5 else 0
            run = 1
        for i in range(size - 10):
            points += 40 * (line[i : i + 11] in ("10111010000", "00001011101"))
    for r in range(size - 1):
        for c in range(size - 1):
            square = grid[r][c] + grid[r][c + 1] + grid[r + 1][c] + grid[r + 1][c + 1]
            points += 3 * (square in (0, 4))
    dark = sum(map(sum, grid)) * 100 / size**2
    return points + 10 * int(abs(dark - 50) / 5)


def make(text: str) -> list[str]:
    """The rows of the code for *text*, "1" for dark, without the empty edge it needs around it."""
    data = text.encode("utf-8")
    for version, (_, groups) in enumerate(_BLOCKS, 1):
        room = sum(blocks * size for blocks, size in groups)
        if len(data) + (2 if version < 10 else 3) <= room:
            break
    else:
        raise ValueError("too long for a QR code")
    frame, fixed = _frame(version)
    size = len(frame)
    bits = "".join(f"{byte:08b}" for byte in _codewords(data, version))
    places = [(r, c) for r, c in _path(size) if not fixed[r][c]]
    best: tuple[int, _Grid] | None = None
    for number, hides in enumerate(_MASKS):
        grid = [row[:] for row in frame]
        for i, (r, c) in enumerate(places):  # a few places stay over, and count as 0
            grid[r][c] = (i < len(bits) and bits[i] == "1") ^ (hides(r, c) == 0)
        _say_mask(grid, number)
        points = _ugly(grid)
        if best is None or points < best[0]:
            best = points, grid
    assert best is not None
    return ["".join(str(int(cell)) for cell in row) for row in best[1]]
