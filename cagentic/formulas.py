"""Work out the formulas of a spreadsheet that Cagentic writes.

Excel works them out when it opens the file. Everything else that shows one only reads the result
that is stored beside the formula: the preview on a phone or a Mac, a mail program, and our own
read_file. So the results are stored too, and the model is told them, because one that adds up
twenty prices by itself gets it wrong.

It knows the functions that everyday tables use. A formula with any other stays without a stored
result (`Unknown`), and Excel fills that in.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Callable, Iterator, Union

Value = Union[float, str, bool, None]  # None is an empty cell
Cells = dict[tuple[int, int], Value]  # (row, column), both from 1


class Unknown(Exception):
    """This can't be worked out here. Excel may well do it."""


class Wrong(Exception):
    """The formula has an error for its result, like #DIV/0!."""


_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<str>\"(?:[^\"]|\"\")*\")"
    r"|(?P<ref>(?:(?:'(?:[^']|'')+'|[^\W\d][\w.]*)!)?\$?[A-Za-z]{1,3}\$?\d{1,7}(?![\w(.])"
    r"(?::\$?[A-Za-z]{1,3}\$?\d{1,7})?)"
    r"|(?P<cols>(?:(?:'(?:[^']|'')+'|[^\W\d][\w.]*)!)?\$?[A-Za-z]{1,3}:\$?[A-Za-z]{1,3}(?![\w(]))"
    r"|(?P<name>[A-Za-z_][\w.]*)|(?P<op><>|<=|>=|[-+*/^&=<>(),%]))"
)
_MOST_CELLS = 2_000_000  # that one workbook may have read for its formulas


def column(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + ord(ch) - 64
    return n


def letters(n: int) -> str:
    out = ""
    while n:
        n, rest = divmod(n - 1, 26)
        out = chr(65 + rest) + out
    return out


def number(value: Value) -> float:
    if value is None or value == "":
        return 0.0
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            raise Wrong("#VALUE!") from None
    return float(value)


def _words(value: Value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return value if isinstance(value, str) else f"{value:.15g}"


class _Range(list):
    """The values of several cells, which functions treat otherwise than a value of their own."""


Arg = Union[Value, _Range]


def _one(arg: Arg) -> Value:
    if isinstance(arg, _Range):
        if len(arg) != 1:
            raise Unknown("a range where one value is meant")
        return arg[0]
    return arg


def _numbers(args: list[Arg]) -> Iterator[float]:
    for arg in args:
        if isinstance(arg, _Range):  # text and yes/no in the cells of a range don't count
            yield from (v for v in arg if isinstance(v, (int, float)) and not isinstance(v, bool))
        else:
            yield number(arg)


def _round(value: float, digits: float, way: Callable[[float], float]) -> float:
    power = 10.0 ** int(digits)
    # 1.005 * 100 is 100.49999999999999, and Excel rounds that up all the same.
    return math.copysign(way(float(f"{abs(value) * power:.15g}")), value) / power


def _fits(value: Value, wanted: Value) -> bool:
    """Whether a cell is one that SUMIF and its like count: ">5", "<>done", "Food", 3."""
    rule = _words(wanted)
    found = re.match(r"(<>|<=|>=|=|<|>)?(.*)", rule, re.DOTALL)
    assert found is not None
    sign, than = found[1] or "=", found[2]
    if re.search(r"[*?~]", than):
        raise Unknown("wildcards")
    try:
        limit = float(than)
    except ValueError:
        same = _words(value).casefold() == than.casefold()
        if sign not in ("=", "<>"):
            raise Unknown("comparing words") from None
        return same == (sign == "=")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return sign == "<>"
    return _compared(sign, float(value), limit)


def _compared(sign: str, a: float | str, b: float | str) -> bool:
    return {
        "=": a == b,
        "<>": a != b,
        "<": a < b,  # type: ignore[operator]
        ">": a > b,  # type: ignore[operator]
        "<=": a <= b,  # type: ignore[operator]
        ">=": a >= b,  # type: ignore[operator]
    }[sign]


def _picked(args: list[Arg]) -> list[Value]:
    where, rule = args[0], _one(args[1])
    what = args[2] if len(args) > 2 else where
    if not isinstance(where, _Range) or not isinstance(what, _Range) or len(where) != len(what):
        raise Unknown("ranges of different sizes")
    return [v for v, test in zip(what, where) if _fits(test, rule)]


def _average(numbers: list[float]) -> float:
    if not numbers:
        raise Wrong("#DIV/0!")
    return math.fsum(numbers) / len(numbers)


def _truths(args: list[Arg]) -> list[bool]:
    return [bool(number(_one(arg))) for arg in args]


_KNOWN = frozenset(
    "SUM AVERAGE MIN MAX MEDIAN PRODUCT COUNT COUNTA COUNTIF SUMIF AVERAGEIF ROUND ROUNDUP ROUNDDOWN "
    "ABS INT SQRT AND OR NOT CONCAT CONCATENATE".split()
)


def _call(name: str, args: list[Arg]) -> Value:
    if name == "SUM":
        return math.fsum(_numbers(args))
    if name == "AVERAGE":
        return _average(list(_numbers(args)))
    if name in ("MIN", "MAX"):
        return (min if name == "MIN" else max)(_numbers(args), default=0.0)
    if name == "MEDIAN":
        found = list(_numbers(args))
        if not found:
            raise Wrong("#NUM!")
        return statistics.median(found)
    if name == "PRODUCT":
        return math.prod(_numbers(args))
    if name == "COUNT":
        return float(sum(1 for _ in _numbers([a for a in args if isinstance(a, _Range)])))
    if name == "COUNTA":
        every = [v for a in args for v in (a if isinstance(a, _Range) else [a])]
        return float(sum(v is not None for v in every))
    if name == "COUNTIF" and len(args) == 2:
        return float(len(_picked(args)))
    if name == "SUMIF" and len(args) in (2, 3):
        return math.fsum(_numbers([_Range(_picked(args))]))
    if name == "AVERAGEIF" and len(args) in (2, 3):
        return _average(list(_numbers([_Range(_picked(args))])))
    if name in ("ROUND", "ROUNDUP", "ROUNDDOWN") and len(args) in (1, 2):
        way = {
            "ROUND": lambda v: math.floor(v + 0.5),
            "ROUNDUP": math.ceil,
            "ROUNDDOWN": math.floor,
        }
        digits = number(_one(args[1])) if len(args) == 2 else 0
        return _round(number(_one(args[0])), digits, way[name])
    if name in ("ABS", "INT", "SQRT") and len(args) == 1:
        value = number(_one(args[0]))
        if name == "SQRT" and value < 0:
            raise Wrong("#NUM!")
        return (
            abs(value)
            if name == "ABS"
            else float(math.floor(value))
            if name == "INT"
            else math.sqrt(value)
        )
    if name in ("AND", "OR") and args:
        return (all if name == "AND" else any)(_truths(args))
    if name == "NOT" and len(args) == 1:
        return not _truths(args)[0]
    if name in ("CONCATENATE", "CONCAT"):
        return "".join(
            _words(v) for a in args for v in (a if isinstance(a, _Range) else _Range([a]))
        )
    raise Unknown(name)


class Book:
    """The cells of all sheets, and the formulas among them, worked out when they are asked for."""

    def __init__(self, sheets: dict[str, Cells], formulas: dict[tuple[str, int, int], str]) -> None:
        self._sheets = {name.casefold(): cells for name, cells in sheets.items()}
        self._formulas = {(s.casefold(), r, c): text for (s, r, c), text in formulas.items()}
        self._size = {
            name: max((row for row, _ in cells), default=0) for name, cells in self._sheets.items()
        }
        for sheet, row, _ in self._formulas:
            self._size[sheet] = max(self._size.get(sheet, 0), row)
        self._done: dict[tuple[str, int, int], Value | Exception] = {}
        self._open: set[tuple[str, int, int]] = set()
        self._read = 0

    def value(self, sheet: str, row: int, col: int) -> Value:
        """What is in a cell. Raises Unknown or Wrong for a formula without a usable result."""
        at = (sheet.casefold(), row, col)
        if at not in self._formulas:
            return self._sheets[at[0]].get((row, col))
        if at not in self._done:
            if at in self._open:
                raise Unknown("it refers to itself")
            self._open.add(at)
            try:
                self._done[at] = _Reader(self, at[0], self._formulas[at]).result()
            except (Unknown, Wrong) as exc:
                self._done[at] = exc
            except OverflowError:
                self._done[at] = Wrong("#NUM!")
            except (ValueError, ArithmeticError, TypeError, RecursionError) as exc:
                self._done[at] = Unknown(str(exc))
            finally:
                self._open.discard(at)
        done = self._done[at]
        if isinstance(done, Exception):
            raise done
        return done

    def area(self, sheet: str, ref: str) -> _Range:
        """The values of "B2:B9", "B:B" or "B2"."""
        name = sheet.casefold()
        if name not in self._sheets:
            raise Wrong("#REF!")
        corners = re.findall(r"([A-Za-z]+)(\d*)", ref.replace("$", ""))
        (left, top), (right, bottom) = corners[0], corners[-1]
        columns = sorted((column(left), column(right)))
        rows = sorted((int(top), int(bottom))) if top else [1, self._size[name]]
        rows[1] = max(rows[0], min(rows[1], self._size[name]))
        self._read += (rows[1] - rows[0] + 1) * (columns[1] - columns[0] + 1)
        if self._read > _MOST_CELLS:
            raise Unknown("too many cells")
        return _Range(
            self.value(name, row, col)
            for row in range(rows[0], rows[1] + 1)
            for col in range(columns[0], columns[1] + 1)
        )


_LEVELS = (("=", "<>", "<", ">", "<=", ">="), ("&",), ("+", "-"), ("*", "/"))


class _Reader:
    """One formula, read from left to right."""

    def __init__(self, book: Book, sheet: str, text: str) -> None:
        self.book, self.sheet, self.at = book, sheet, 0
        self.tokens: list[tuple[str, str]] = []
        text, at = text.strip().removeprefix("="), 0
        while at < len(text.rstrip()):
            found = _TOKEN.match(text, at)
            if not found:
                raise Unknown(text[at:])
            kind = str(found.lastgroup)
            self.tokens.append((kind, found[kind]))
            at = found.end()

    def result(self) -> Value:
        value = self._level(0)
        if self.at < len(self.tokens):
            raise Unknown("more than one value")
        value = _one(value)
        return 0.0 if value is None else value

    def _next(self, *wanted: str) -> str:
        if self.at < len(self.tokens):
            kind, text = self.tokens[self.at]
            if kind == "op" and text in wanted:
                self.at += 1
                return text
        return ""

    def _level(self, n: int) -> Arg:
        if n == len(_LEVELS):
            return self._power()
        left = self._level(n + 1)
        while sign := self._next(*_LEVELS[n]):
            left = self._count(sign, _one(left), _one(self._level(n + 1)))
        return left

    def _count(self, sign: str, a: Value, b: Value) -> Value:
        if sign == "&":
            return _words(a) + _words(b)
        if sign in _LEVELS[0]:
            a = ("" if isinstance(b, str) else 0.0) if a is None else a
            b = ("" if isinstance(a, str) else 0.0) if b is None else b
            if isinstance(a, str) and isinstance(b, str):
                return _compared(sign, a.casefold(), b.casefold())
            if (
                isinstance(a, str)
                or isinstance(b, str)
                or isinstance(a, bool) != isinstance(b, bool)
            ):
                if sign in ("=", "<>"):
                    return sign == "<>"
                raise Unknown("comparing a word with a number")
            return _compared(sign, float(a), float(b))
        x, y = number(a), number(b)
        if sign == "/" and y == 0:
            raise Wrong("#DIV/0!")
        return {"+": x + y, "-": x - y, "*": x * y}[sign] if sign != "/" else x / y

    def _power(self) -> Arg:
        # In a spreadsheet -2^2 is 4: the sign belongs to the number.
        left = self._signed()
        while self._next("^"):
            base, exponent = number(_one(left)), number(_one(self._signed()))
            if base == 0 and exponent < 0:
                raise Wrong("#DIV/0!")
            left = math.pow(base, exponent)
        return left

    def _signed(self) -> Arg:
        if sign := self._next("-", "+"):
            value = self._signed()
            return -number(_one(value)) if sign == "-" else value
        value = self._atom()
        while self._next("%"):
            value = number(_one(value)) / 100
        return value

    def _atom(self) -> Arg:
        if self._next("("):
            value = self._level(0)
            if not self._next(")"):
                raise Unknown("a bracket is missing")
            return value
        if self.at >= len(self.tokens):
            raise Unknown("it ends too soon")
        kind, text = self.tokens[self.at]
        self.at += 1
        if kind == "num":
            return float(text)
        if kind == "str":
            return text[1:-1].replace('""', '"')
        if kind in ("ref", "cols"):
            sheet, _, cells = text.rpartition("!")
            name = sheet[1:-1].replace("''", "'") if sheet.startswith("'") else sheet
            return self.book.area(name or self.sheet, cells)
        if kind == "name" and text.upper() in ("TRUE", "FALSE"):
            return text.upper() == "TRUE"
        if kind == "name" and self._next("("):
            return self._function(text.upper())
        raise Unknown(text)

    def _function(self, name: str) -> Arg:
        # Of these, only what counts is worked out: IF(B2=0, 0, A2/B2) has no error in it.
        if name in ("IF", "IFERROR"):
            return self._choice(name)
        if name not in _KNOWN:  # before its arguments: one of them may have an error it deals with
            raise Unknown(name)
        args: list[Arg] = []
        if not self._next(")"):
            args.append(self._level(0))
            while self._next(","):
                args.append(self._level(0))
            if not self._next(")"):
                raise Unknown("a bracket is missing")
        return _call(name, args)

    def _choice(self, name: str) -> Arg:
        starts, depth = [self.at], 1
        while depth:
            if self.at >= len(self.tokens):
                raise Unknown("a bracket is missing")
            kind, text = self.tokens[self.at]
            self.at += 1
            if kind == "op":
                depth += (text == "(") - (text == ")")
                if text == "," and depth == 1:
                    starts.append(self.at)
        end, parts = self.at, [*starts, self.at]

        def part(n: int) -> Arg:
            self.at = parts[n]
            value = self._level(0)
            if self.at != parts[n + 1] - 1:
                raise Unknown("more than one value")
            return value

        try:
            if name == "IFERROR" and len(starts) == 2:
                try:
                    return _one(part(0))
                except Wrong:
                    return part(1)
            if name == "IF" and len(starts) in (2, 3):
                if number(_one(part(0))):
                    return part(1)
                return part(2) if len(starts) == 3 else False
            raise Unknown(name)
        finally:
            self.at = end
