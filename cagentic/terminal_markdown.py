"""Markdown for the terminal, drawn while it is being written.

A terminal is written once, from the top down. The renderer before this one saw a line in
pieces and left the edge of the window to the terminal: words were cut in two there and went on
at the very left, and tables, quotes, rules and code fences stood on the screen as they were
typed. An answer opened again later looked different from the same answer live.

Here it is known what a line is before anything of it is drawn, and words go to the next line as
a whole, below the text they belong to. The rules are those of the page (`md()` in
gateway_assets/app.js), so one answer reads the same in both. What comes out never depends on
where the stream was cut into pieces.

The trade: a word appears once it is complete, **bold** once it is closed, a row of a table once
it is written. A table whose columns grow is drawn again in place, for as long as it is on the
screen; where the cursor can't be moved, it is drawn when it is complete.

A leaf: it imports nothing from the package. ui.py gives it the colours and the window.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Callable, NamedTuple

from .cards import begins_card, from_block

Style = tuple[str, ...]  # names, the outermost first; ui.py knows the colour of each
Piece = tuple[Style, str]
Paint = Callable[[Style, str], str]

# How far the end of **bold** or `code` may be from its beginning. One that never ends must not
# hold a whole paragraph back.
HOLD = 200

_SGR = re.compile(r"\x1b\[[0-9;]*m")


def char_width(char: str) -> int:
    """How many columns a character takes."""
    if char == "\ufe0f":
        return 1  # turns the narrow sign before it into an emoji of two columns
    if not char or unicodedata.combining(char):
        return 0
    if unicodedata.category(char) in {"Cc", "Cf", "Mn", "Me"}:
        return 0
    return 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1


def text_width(text: str) -> int:
    return sum(char_width(char) for char in _SGR.sub("", text))


# ---------- a line of text: **bold**, `code`, links, maths ----------

# Letters of a script that writes without spaces.
_WIDE = "\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe6f\uff01-\uff60\U00020000-\U0003fffd"
_WIDE_LETTER = re.compile(f"[{_WIDE}]")
# The end of the last word, or of the last of those letters.
_SETTLED = re.compile(rf".*[\s{_WIDE}]", re.DOTALL)

# What may mean something. A path on Windows is not a row of escapes, and an address may hold any
# of the signs.
_MARKUP = re.compile(
    r"(?P<path>(?:(?<![A-Za-z0-9])[A-Za-z]:|%\w+%|(?<![^\s(])(?:~|\.{1,2})|\\\\[\w.$-]+)\\[^\s|*?`]*)"
    rf"|(?P<url>https?://[^\s<`{_WIDE}]+)"
    r"|(?P<tick>`+)"
    r"|(?P<tex>\\\(|\\\[|\$\$?)"
    r"|(?P<escape>\\[\\`*_{}\[\]()#+\-.!|~$])"
    r"|(?P<entity>&(?:nbsp|lt|gt|amp|quot|#\d{1,6}|#x[\da-fA-F]{1,6});)"
    r"|(?P<tag><br\s*/?>|<step\s+\d+(?:\s*/\s*\d+)?\s*>|<https?://[^\s>]+>)"
    r"|(?P<begun><(?:br|step)\s[\d\s/]*$)"
    r"|(?P<link>!?\[)"
    r"|(?P<mark>\*{1,3}|_{1,2}|~~)",
    re.IGNORECASE,
)
_LINK = re.compile(
    r"(!?)\[((?:[^\[\]]|\[[^\[\]]*\]){0,200})\]"
    r"\(\s*((?:[^()\s]|\([^()\s]*\)){1,2000})(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
# The same, not there as a whole yet.
_LINK_BEGUN = re.compile(
    r"!?\[(?:[^\[\]]|\[[^\[\]]*\]){0,200}(?:\[[^\[\]]*|\]"
    r"(?:\(\s*(?:[^()\s]|\([^()\s]*\)){0,2000}(?:\([^()\s]*|\s+(?:\"[^\"]*\"?|'[^']*'?)?\s*)?)?)?$"
)
_STEP = re.compile(r"<step\s+(\d+)(?:\s*/\s*(\d+))?\s*>", re.IGNORECASE)
_URL_END = re.compile(r"(?:[.,;:!?*_~'\"\]]|\))$")
_BREAK: Style = ("break",)  # a piece that is a new row, and with no text one only where it's needed


def inline(
    text: str, style: Style = (), before: str = "", final: bool = True
) -> tuple[list[Piece], int]:
    """`text` as styled pieces, and how much of it they stand for.

    Unless it is `final`, more of the line will come: a word, or a **span**, that could go on is
    left for the next time. `before` is the character in front of `text`."""
    pieces: list[Piece] = []

    def add(what: Style, piece: str) -> None:
        if not piece:
            return
        if pieces and pieces[-1][0] == what and what != _BREAK:
            piece = pieces.pop()[1] + piece
        pieces.append((what, piece))

    settled = _SETTLED.match(text)
    limit = len(text) if final else (settled.end() if settled else 0)
    at = 0
    while at < limit:
        found = _MARKUP.search(text, at)
        if found is None or found.start() >= limit:
            add(style, text[at:limit])
            at = limit
            break
        if found.start() > at:
            add(style, text[at : found.start()])
            at = found.start()
        kind, sign = found.lastgroup, found.group()
        previous = text[at - 1] if at else before
        more = not final and len(text) - at < HOLD + 16  # its end may still come
        end = 0
        if kind in {"path", "url"} and found.end() == len(text) and more:
            break
        elif kind == "path" or kind == "escape":
            add(style, sign if kind == "path" else sign[1])
            end = found.end()
        elif kind == "url":
            while (tail := _URL_END.search(sign)) and not (
                tail.group() == ")" and sign.count("(") >= sign.count(")")
            ):
                sign = sign[:-1]
            add(style, sign)
            end = at + len(sign)
        elif kind == "entity":
            add(style, html.unescape(sign).replace("\xa0", " "))
            end = found.end()
        elif kind == "tag":
            step = _STEP.match(sign)
            if step:
                of = f" of {step.group(2)}" if step.group(2) else ""
                pieces += [(_BREAK, ""), ((*style, "step"), f"Step {step.group(1)}{of}")]
                pieces.append((_BREAK, ""))
            elif sign[1] in "hH":
                add((*style, "link"), sign[1:-1])
            else:
                pieces.append((_BREAK, "\n"))
            end = found.end()
        elif kind == "begun":
            if more:
                break
        elif kind == "tick":
            close = _ticks(text, found.end(), len(sign), found.end() + HOLD)
            if close + len(sign) == len(text) and not final:
                break  # one more backtick, and that was not its end
            if close >= 0:
                code = text[found.end() : close]
                if code[:1] == code[-1:] == " " and code.strip():
                    code = code[1:-1]
                add((*style, "code"), code)
                end = close + len(sign)
            elif more:
                break
        elif kind == "tex":
            body, end = _maths(text, at, sign, previous, more)
            if end < 0:
                break
            if end:
                add((*style, "tex"), body)
            elif sign[0] == "\\":  # an escaped bracket after all
                add(style, sign[1])
                end = found.end()
        elif kind == "link":
            link = _LINK.match(text, at)
            if link:
                _add_link(add, style, link)
                end = link.end()
            elif not final and _LINK_BEGUN.match(text, at):
                break
        elif kind == "mark":
            span = _span(text, at, sign, previous, final)
            if span is None:
                break
            if span:
                names, start, stop, end = span
                if end == len(text) and not final and sign[0] in "*_":
                    break  # what follows decides whether that was its end
                inner, _used = inline(text[start:stop], (*style, *names))
                for what, piece in inner:
                    add(what, piece)
        if not end:
            add(style, sign)
            end = at + len(sign)
        at = end
    return pieces, at


def _ticks(text: str, start: int, count: int, stop: int) -> int:
    """Where the code that begins at `start` ends: at as many backticks as opened it."""
    for run in re.finditer("`+", text[start:stop]):
        if len(run.group()) == count and run.start():
            return start + run.start()
    return -1


def _add_link(add: Callable[[Style, str], None], style: Style, link: re.Match) -> None:
    label, address = link.group(2).strip(), link.group(3)
    where = re.sub("^mailto:", "", address, flags=re.IGNORECASE)
    if link.group(1):
        label = label or "image"
    if address.lower().startswith("data:"):
        add((*style, "link"), label)
        return
    if not label or label.strip("`") in {address, where}:
        add((*style, "link"), where)
        return
    for what, piece in inline(label, (*style, "link"))[0]:
        add(what, piece)
    add(style, " ")
    add((*style, "url"), f"({where})")


def _span(
    text: str, at: int, sign: str, before: str, final: bool
) -> tuple[Style, int, int, int] | tuple[()] | None:
    """The emphasis that begins at `at`: its styles, its text from and to, and its end.

    () if it is only a sign, None if the rest has to come first."""
    after = text[at + len(sign) : at + len(sign) + 1]
    more = not final and len(text) - at < HOLD + 16
    word_before = before.isalnum() or before == "_"
    tries: list[tuple[str, Style]] = []
    if sign == "***":
        tries = [("***", ("bold", "italic")), ("**", ("bold",)), ("*", ("italic",))]
    elif sign == "**":
        tries = [("**", ("bold",))]
    elif sign == "~~":
        tries = [("~~", ("strike",))]
    elif sign == "__":
        tries = [] if word_before else [("__", ("bold",))]
    elif sign == "*":
        tries = [] if word_before or before in {"*", "\\", ")", "]"} else [("*", ("italic",))]
    elif not word_before:
        tries = [("_", ("italic",))]
    if not after or after.isspace():
        return ()
    for mark, names in tries:
        start = at + len(mark)
        close = _closing(text, start, mark, start + HOLD, more)
        if close < 0 and more:
            return None  # "***": what looks like the end of a shorter mark may belong to this one
        if close < 0:
            continue
        end, following = close + len(mark), text[close + len(mark) : close + len(mark) + 1]
        inside = text[start:close]
        if mark == "*" and (following.isdigit() or following in {"_", "*"}):
            continue
        if mark in {"_", "__"} and (following.isalnum() or following == "_"):
            continue
        # __init__ is a name: only words, or something that ends in a sign, are made bold.
        if mark == "__" and not re.search(r"\s", inside) and (inside[-1].isalnum()):
            continue
        return names, start, close, end
    return ()


def _closing(text: str, start: int, mark: str, stop: int, more: bool) -> int:
    """Where the `mark` stands that ends the emphasis beginning at `start`, or -1.

    With `more` to come, also -1 where something inside of it is open: its end decides."""
    at, stop = start, min(len(text), stop)
    while at < stop:
        if text[at] == "\\":
            at += 2
            continue
        if text[at] == "`":
            count = len(text[at:]) - len(text[at:].lstrip("`"))
            close = _ticks(text, at + count, count, stop)
            if more and (close < 0 or close + count == len(text)):
                return -1
            at = close + count if close >= 0 else at + count
            continue
        if text.startswith(mark, at):
            if mark == "*" and text.startswith("**", at):  # **bold** inside of *this*
                close = _closing(text, at + 2, "**", stop, more)
                if more and close < 0:
                    return -1
                at = close + 2 if close >= 0 else at + 2
                continue
            if at > start and not text[at - 1].isspace():
                return at
        elif mark in {"_", "__"} and text[at] == "_":
            return -1
        at += 1
    return -1


def _maths(text: str, at: int, sign: str, before: str, more: bool) -> tuple[str, int]:
    """The formula that begins at `at`, and its end. 0: it is none. -1: the rest has to come."""
    end_sign = {"\\(": "\\)", "\\[": "\\]"}.get(sign, sign)
    start = at + len(sign)
    if sign == "$":
        # One dollar is mostly money. Maths has something that a price does not.
        if before.isalnum() or before in {"_", "$", "\\"} or text[start : start + 1].isspace():
            return "", 0
        if re.match(r"[\d.,]+\S*?[)\].,;:!?%]*\s", text[start:]) and not re.match(
            r"\S*[\\^_=]", text[start:]
        ):
            return "", 0
        close = text.find("$", start, start + HOLD)
        if close < 0:
            return "", -1 if more else 0
        if more and close + 1 == len(text):
            return "", -1  # a digit behind it, and it was money
        body, after = text[start:close], text[close + 1 : close + 2]
        if not body or body[-1] in " \\" or after.isalnum() or after in {"_", "$"}:
            return "", 0
        if not re.search(r"[\\^_=]|^[A-Za-z]$|^[A-Za-z]\W", body):
            return "", 0
        return tex(body), close + 1
    close = text.find(end_sign, start, start + HOLD)
    if close < 0:
        return "", -1 if more else 0
    return (tex(text[start:close]), close + 2) if text[start:close].strip() else ("", 0)


_TEX = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ",
    "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ",
    "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ",
    "Omega": "Ω", "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "ast": "∗",
    "circ": "∘", "bullet": "•", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠",
    "neq": "≠", "approx": "≈", "equiv": "≡", "sim": "∼", "cong": "≅", "propto": "∝", "ll": "≪",
    "gg": "≫", "infty": "∞", "partial": "∂", "nabla": "∇", "sum": "∑", "prod": "∏", "int": "∫",
    "oint": "∮", "sqrt": "√", "to": "→", "rightarrow": "→", "leftarrow": "←",
    "leftrightarrow": "↔", "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔",
    "implies": "⇒", "iff": "⇔", "mapsto": "↦", "in": "∈", "notin": "∉", "subset": "⊂",
    "subseteq": "⊆", "supset": "⊃", "supseteq": "⊇", "cup": "∪", "cap": "∩", "setminus": "∖",
    "emptyset": "∅", "varnothing": "∅", "forall": "∀", "exists": "∃", "neg": "¬", "land": "∧",
    "wedge": "∧", "lor": "∨", "vee": "∨", "oplus": "⊕", "otimes": "⊗", "perp": "⊥",
    "parallel": "∥", "mid": "|", "angle": "∠", "ldots": "…", "dots": "…", "cdots": "⋯",
    "vdots": "⋮", "prime": "′", "hbar": "ℏ", "ell": "ℓ", "langle": "⟨", "rangle": "⟩",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "therefore": "∴", "because": "∵",
    "quad": "  ", "qquad": "    ", "left": "", "right": "", "big": "", "Big": "", "bigg": "",
    "Bigg": "", "bigl": "", "bigr": "", "displaystyle": "", "textstyle": "", "limits": "",
    "nolimits": "",
}  # fmt: skip
_TEX_SETS = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "P": "ℙ", "E": "𝔼"}
_TEX_ARG = r"\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
_RAISED = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_LOWERED = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")


def tex(text: str) -> str:
    """Maths as text. Hardly a local model leaves LaTeX out. Not typesetting, only readable."""

    def swap(pattern: str, put: "str | Callable[[re.Match], str]", s: str) -> str:
        for _ in range(8):
            changed = re.sub(pattern, put, s)
            if changed == s:
                break
            s = changed
        return s

    def part(s: str) -> str:
        return s if re.fullmatch(r"[\w.√⁰¹²³⁴⁵⁶⁷⁸⁹₀-₉]*", s) else f"({s})"

    def root(m: re.Match) -> str:
        return (m.group(1) or "").translate(_RAISED) + "√" + part(tex(m.group(2)))

    def shifted(m: re.Match) -> str:
        body = m.group(2) if m.group(2) is not None else m.group(3)
        table = _RAISED if m.group(1) == "^" else _LOWERED
        if body and all(ord(char) in table for char in body):
            return body.translate(table)
        return m.group(1).replace("_", "\x04").replace("^", "\x05") + (
            body if len(body) == 1 else f"({body})"
        )

    s = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\{[lcr|\s]*\})?", "", text)
    s = s.replace("\\{", "\x02").replace("\\}", "\x03")
    s = swap(
        r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|mathsf|mathcal|operatorname|boxed|overline"
        rf"|vec|hat|bar)\*?{_TEX_ARG}",
        r"\1",
        s,
    )
    s = re.sub(r"\\mathbb\{(\w)\}", lambda m: _TEX_SETS.get(m.group(1), m.group(1)), s)
    s = swap(
        rf"\\[dt]?frac\s*{_TEX_ARG}\s*{_TEX_ARG}",
        lambda m: f"{part(tex(m.group(1)))}/{part(tex(m.group(2)))}",
        s,
    )
    s = swap(rf"\\sqrt\s*(?:\[([^\]]*)\])?\s*{_TEX_ARG}", root, s)
    s = re.sub(r"\\\\(?:\[[^\]]*\])?", "\n", s)
    s = re.sub(r"\\[,;:! ]", " ", s).replace("&", " ").replace("~", " ")
    s = re.sub(r"\\([A-Za-z]+)", lambda m: _TEX.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\([%$#_])", lambda m: "\x04" if m.group(1) == "_" else m.group(1), s)
    s = swap(rf"([\^_])(?:{_TEX_ARG}|([^\s{{}}]))", shifted, s)
    s = re.sub("[{}]", "", s)
    s = s.replace("\x02", "{").replace("\x03", "}").replace("\x04", "_").replace("\x05", "^")
    return "\n".join(line.strip() for line in s.strip().split("\n"))


# ---------- rows of the window ----------

_TOKENS = re.compile(rf"\s+|[{_WIDE}]|[^\s{_WIDE}]+")
# What may not begin a row, and what may not end one, in a script that breaks anywhere.
_NOT_FIRST = set(
    "。、，．：；！？）］｝」』】》〉…ー々ぁぃぅぇぉっゃゅょァィゥェォッャュョ,.:;!?)]}%"
)
_NOT_LAST = set("（［｛「『【《〈([{$")


class _Rows:
    """Puts styled words on the rows of a window, one after the other."""

    def __init__(
        self,
        paint: Paint,
        width: Callable[[], int],
        first: str,
        base: str,
        columns: Callable[[], int] | None = None,
    ) -> None:
        self.paint = paint
        self.width = width
        self.first: str | None = first  # in front of the very first row, base in front of others
        self.base = base
        self.columns = columns  # of a terminal, which goes on by itself with a word too long for it
        self.margin: list[Piece] = []  # between that and the text, on every row
        self.lead: list[Piece] | None = None  # the same on the next row only: "1. "
        self.out: list[str] = []
        self.begun = False  # this row has its margin
        self.empty = True  # and nothing after it
        self.col = 0
        self.down = 0  # rows to go down before the next text
        self.word: list[Piece] = []
        self.gap: list[Piece] = []
        self.blank = ""  # what an empty row shows: the rail of a quote
        self.prefix = ""  # of the row begun last

    def take(self) -> str:
        done, self.out = "".join(self.out), []
        return done

    def put(self, pieces: list[Piece]) -> None:
        for style, text in pieces:
            if style == _BREAK:
                if text or not self.empty or self.word:
                    self.end()
                continue
            for token in _TOKENS.findall(text):
                if token.isspace():
                    self._word()
                    token = token.replace("\t", "    ")
                    if self.gap and self.gap[-1][0] == style:
                        self.gap[-1] = (style, self.gap[-1][1] + token)
                    elif not self.empty:
                        self.gap.append((style, token))
                    continue
                last = self.word[-1][1][-1] if self.word else ""
                if (
                    last
                    and _WIDE_LETTER.search(last + token[0])
                    and token[0] not in _NOT_FIRST
                    and last not in _NOT_LAST
                ):
                    self._word()
                if self.word and self.word[-1][0] == style:
                    self.word[-1] = (style, self.word[-1][1] + token)
                else:
                    self.word.append((style, token))

    def end(self) -> None:
        """The line is over. The next one begins when there is something to put on it."""
        self._word()
        if not self.begun and self.lead:
            self.start()  # an item without text
        if self.begun:
            self._close_row()
            self.down = 1

    def space(self, rail: str = "") -> None:
        """An empty row before whatever comes next, if anything came before and does come."""
        if self.down and self.first is None:
            self.down, self.blank = 2, rail

    def start(self) -> None:
        """Go to the next row and draw its margin."""
        if self.begun:
            return
        lead = self.margin if self.lead is None else self.lead
        self.lead = None
        prefix = self.base if self.first is None else self.first
        self.first = None
        if self.down:
            self.out.append("\n" + (self.blank + "\n" if self.down > 1 else ""))
        self.down, self.blank = 0, ""
        self.prefix = prefix + self.painted(lead)
        self.out.append(self.prefix)
        self.col = text_width(self.prefix)
        self.begun, self.empty = True, True

    def painted(self, pieces: list[Piece]) -> str:
        return "".join(self.paint(style, text) for style, text in pieces)

    def raw(self, text: str, columns: int) -> None:
        """Text that is already as it should be."""
        self.start()
        self.out.append(text)
        self.col += columns
        self.empty = False

    def _close_row(self) -> None:
        self.begun, self.empty, self.gap = False, True, []

    def _word(self) -> None:
        word, self.word = self.word, []
        if not word:
            return
        need = sum(text_width(text) for _style, text in word)
        gap = sum(text_width(text) for _style, text in self.gap)
        if self.begun and not self.empty and self.col + gap + need > self.width():
            self._close_row()
            self.down = 1
        self.start()
        if self.gap:
            self.out += [self.paint(style, text) for style, text in self.gap]
            self.col += gap
            self.gap = []
        self.empty = False
        if self.col + need <= self.width() or self.columns:
            # A long address stays in one piece: the terminal goes on with it on the next row by
            # itself, and there it can still be clicked and copied.
            self.out += [self.paint(style, text) for style, text in word]
            self.col += need
            if self.columns and self.col > (columns := self.columns()):
                self.col = (self.col - 1) % columns + 1
            return
        for style, text in word:
            for char in text:
                size = char_width(char)
                if self.col + size > self.width() and not self.empty:
                    self._close_row()
                    self.down = 1
                    self.start()
                self.out.append(self.paint(style, char))
                self.col += size
                self.empty = False


# ---------- tables ----------

_LEAST = 6  # columns a column of a table keeps, if its text is that long
_WORD = 16  # and for a word it keeps up to so many, while another column can give some


def _cells(line: str) -> list[str]:
    """A "|" that is escaped or inside `code` belongs to the cell."""
    line = re.sub(r"^\|", "", line.strip())
    cells = [m.group() for m in re.finditer(r"(?:\\\||`[^`]*`|[^|])*(?:\||$)", line)]
    while cells and cells[-1] == "":
        cells.pop()
    return [re.sub(r"\|$", "", c).replace("\\|", "|").strip() for c in cells]


_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*")


def _wrapped(pieces: list[Piece], room: int, paint: Paint) -> list[tuple[str, int]]:
    """The rows that `pieces` take in a column of `room`, with the width of each."""
    rows = _Rows(paint, lambda: room, "", "")
    rows.put(pieces)
    rows.end()
    return [(row, text_width(row)) for row in rows.take().split("\n")]


class _Grid:
    """The rows of a table so far, and what they look like in columns of some width."""

    def __init__(self, header: list[str], aligns: list[str], paint: Paint) -> None:
        self.paint = paint
        self.aligns = aligns
        self.cells: list[list[list[Piece]]] = []
        self.sizes = [1] * len(aligns)  # what each column needs for the longest of its cells
        self.words = [1] * len(aligns)  # and for the longest of its words
        self.shown: dict[int, list[str]] = {}
        self.shown_in: list[int] = []
        self.add(header)

    def add(self, row: list[str]) -> None:
        # A row with too few or too many "|" must not shift the others or lose what it says.
        count = len(self.aligns)
        texts = [*row[: count - 1], " | ".join(row[count - 1 :])] if len(row) > count else row
        style: Style = () if self.cells else ("th",)
        self.cells.append([inline(text, style)[0] for text in [*texts, *[""] * count][:count]])
        for column, cell in enumerate(self.cells[-1]):
            rows = _wrapped(cell, 10_000, lambda _style, text: text)
            words = [text_width(word) for text, _size in rows for word in text.split()]
            self.sizes[column] = max(self.sizes[column], *(size for _text, size in rows))
            self.words[column] = max(self.words[column], min(_WORD, max(words, default=1)))

    def widths(self, room: int) -> list[int]:
        """How wide its columns are, or [] if there is no room for them side by side.

        A table too wide for the window has its longest columns wrapped."""
        widths = list(self.sizes)
        room -= 3 * (len(widths) - 1)
        while sum(widths) > room and max(widths) > _LEAST:
            most = max(
                range(len(widths)),
                key=lambda n: (widths[n] > self.words[n], widths[n], self.words[n]),
            )
            most = most if widths[most] > _LEAST else widths.index(max(widths))
            widths[most] -= 1
        return widths if sum(widths) <= room else []

    def row(self, number: int, widths: list[int]) -> list[str]:
        if widths != self.shown_in:
            self.shown, self.shown_in = {}, widths
        if number not in self.shown:
            self.shown[number] = self._row(number, widths)
        return self.shown[number]

    def _row(self, number: int, widths: list[int]) -> list[str]:
        shown = [_wrapped(c, w, self.paint) for c, w in zip(self.cells[number], widths)]
        lines = []
        for at in range(max(len(cell) for cell in shown)):
            parts = []
            for cell, size, align in zip(shown, widths, self.aligns):
                text, used = cell[at] if at < len(cell) else ("", 0)
                spare = max(0, size - used)
                left = {"right": spare, "center": spare // 2}.get(align, 0)
                parts.append(" " * left + text + " " * (spare - left))
            lines.append(self.paint(("rail",), " │ ").join(parts).rstrip())
        return lines

    def rule(self, widths: list[int]) -> str:
        return self.paint(("rule",), "─┼─".join("─" * size for size in widths))

    def listed(self, number: int, room: int) -> list[str]:
        """A row as lines of "column: value"."""
        lines = [""] if number > 1 else []
        for title, cell in zip(self.cells[0], self.cells[number]):
            pieces = [*title, (("th",), ": "), *cell]
            lines += [text for text, _size in _wrapped(pieces, room, self.paint)]
        return lines

    def lines(self, room: int) -> tuple[list[str], list[int], bool]:
        """All of it: the rows of the screen, the width of the columns, whether rows wrap."""
        widths, count = self.widths(room), len(self.cells)
        if not widths:
            rows = range(1, count) if count > 1 else range(count)
            return [line for number in rows for line in self.listed(number, room)], [], False
        shown = [self.row(number, widths) for number in range(count)]
        tall = any(len(row) > 1 for row in shown[1:])
        lines = [*shown[0], self.rule(widths)]
        for number, row in enumerate(shown[1:]):
            # Where rows take more than one line, it takes a line between them to tell them apart.
            lines += [self.rule(widths)] if tall and number else []
            lines += row
        return lines, widths, tall


# ---------- a whole answer ----------

_FENCE = re.compile(r"(\s*)(`{3,}|~{3,})\s*([^\s`]*)[^`]*")
_GLUED = re.compile(r"([^`]*(?::\s*|[^\s`]\s*(?=`{3,}\w)))(`{3,}[\w+#.-]*)\s*")
_GLUED_END = re.compile(r"([^`]*[^\s`])\s*(`{3,})\s*")
_ITEM = re.compile(r"([-*+•]|\d{1,9}[.)])(\s+|$)")
_RULE = re.compile(r"([-*_])(?:\s*\1){2,}\s*")
_HEADING = re.compile(r"(#{1,6})\s+(.+?)(?:\s+#+)?\s*")
_TASK = re.compile(r"\[([ xX])\]\s+")
_TASK_BEGUN = re.compile(r"\[(?:[ xX](?:\]\s*)?)?")
# The beginning of a line that can still become something else than text.
_OPEN = re.compile(r"(?:`+|~+|#{1,6}|\d{1,9}[.)]?|>|[+•]|\\|\$|\[[ xX]?\]?|([-*_])(?:\s*\1)*)?\s*")
_WHOLE = re.compile(r"`{3}|~{3}|#{1,6}\s|\||\\\[|\$\$")  # known only once the line is complete


class _Item(NamedTuple):
    source: int  # how far in the item is, as it was written
    text: int  # and its text, on the screen


class _Code(NamedTuple):
    indent: int
    fence: str
    lang: str
    quotes: int


class Markdown:
    """One answer on its way to the screen: feed() what arrives, close() at its end."""

    def __init__(
        self,
        paint: Paint,
        width: Callable[[], int],
        *,
        first: str = "",
        base: str = "",
        columns: Callable[[], int] | None = None,
        height: int = 0,
        highlight: "Callable[[str, str], list[str] | None] | None" = None,
    ) -> None:
        self.paint = paint
        self.rows = _Rows(paint, width, first, base, columns)
        self.height = height  # rows of the window that can be drawn again, 0 for none
        self.highlight = highlight
        self.src = ""  # what has not been drawn yet
        self.line = ""  # what has been, of the line it belongs to
        self.style: Style = ()
        self.items: list[_Item] = []  # the list items that this line may belong to
        self.quotes = 0  # how many quotes the line before was in
        self.deep = 0  # and this one
        self.after_text = False  # the line before was text, and it was not blank
        self.in_text = False  # a line of text that is not complete yet
        self.behind = ""  # "quote" or "item": what this line has begun with
        self.code: _Code | None = None
        self.code_lines: list[str] = []
        self.code_col = 0
        self.nested = 0
        self.maths: list[str] | None = None
        self.plan: str | None = None  # what stands in a <plan>, as long as it is open
        self.card: str | None = None  # and in a ```hud block, which the app draws as a chart
        self.maybe: _Code | None = None  # the code that it is if it turns out to be no card
        self.header: str | None = None  # a line that is a table's first, if the next one says so
        self.table: _Grid | None = None
        self.drawn: list[str] = []
        self.widths: list[int] = []
        self.tall = self.frozen = False
        self.table_prefix = ("", "")
        self.table_room = 0

    # -- what comes in, line by line --

    def feed(self, text: str) -> str:
        """Take more of the answer, and give what is to be written."""
        self.src += text
        while True:
            if self.plan is not None and not self._past_plan():
                return self.rows.take()
            if self.card is not None and not self._past_card():
                return self.rows.take()
            line, newline, rest = self.src.partition("\n")
            if not newline:
                self._part()
                return self.rows.take()
            self.src = line
            self._whole()
            self.src, self.line = rest, ""

    def close(self) -> str:
        """The answer is over: whatever was waiting for more is drawn as it is."""
        if self.src or self.in_text or self.behind:
            self._whole()
        self.src = self.line = ""
        if self.plan is not None:
            self._past_plan(final=True)
            return self.feed("") + self.close()
        if self.card is not None:
            self._past_card(final=True)
            return self.feed("") + self.close()
        self._end_table()
        self._end_maths()
        self.rows.end()
        self.rows.down = 0
        return self.rows.take()

    def _past_plan(self, final: bool = False) -> bool:
        """Leave out what a <plan> says: it has a panel of its own. False until it is over."""
        self.plan, self.src = (self.plan or "") + self.src, ""
        end = self.plan.lower().find("</plan>")
        behind = self.plan[end + 7 :].lstrip(" \t") if end >= 0 else ""
        if not behind and not final:
            return False
        if end < 0:  # never finished, so nothing else shows it
            behind = self.plan
        self.src, self.plan = behind.removeprefix("\n"), None
        return True

    def _past_card(self, final: bool = False) -> bool:
        """Put a card in words. It stood here as the JSON it is written in. False until it is over."""
        self.card, self.src = (self.card or "") + self.src, ""
        if self.maybe is not None:
            is_card = begins_card(self.card)
            if is_card is None and not final:
                return False
            if not is_card:
                self._begin_code(self.maybe)
                self.src, self.card, self.maybe = self.card, None, None
                return True
            self.maybe = None
        end = re.search(r"\n?[ \t]*```[ \t]*(?:\n|$)", self.card)
        if end is None or (end[0][-1:] != "\n" and not final):
            if not final:
                return False
            source, behind = self.card, ""
        else:
            source, behind = self.card[: end.start()], self.card[end.end() :]
        shown = from_block(source)
        if shown:
            self.src, self.card = f"{shown}\n\n{behind}", None
            return True
        # What can't be read is shown as it was written.
        self._begin_code(_Code(0, "```", "json", self.quotes))
        self.src, self.card = f"{source}\n```\n\n{behind}", None
        return True

    def _took(self, count: int) -> None:
        self.line += self.src[:count]
        self.src = self.src[count:]

    def _text(self, final: bool) -> None:
        pieces, used = inline(self.src, self.style, self.line[-1:], final)
        self.rows.put(pieces)
        self._took(used)

    def _part(self) -> None:
        """Draw what can be drawn of a line that is still being written."""
        while self.src:
            if self.in_text:
                self._text(final=False)
                return
            if self.code is not None:
                self._code_part()
                return
            if self.maths is not None:
                return
            if not self.behind:
                bare = self.src.lstrip()
                if self.table is not None:
                    if not bare or bare[0] == "|":
                        return
                    self._end_table()
                if self.header is not None:
                    if not bare.strip("|:- \t"):
                        return
                    self._no_table()
            if not self._begin(whole=False):
                return

    def _whole(self) -> None:
        """Draw the rest of a line that is complete."""
        while True:
            if self.in_text:
                glued = _GLUED.fullmatch(self.line + self.src)
                if glued and len(glued.group(1)) >= len(self.line):
                    fence = self.src[len(glued.group(1)) - len(self.line) :]
                    self.src = self.src[: len(self.src) - len(fence)]
                    self._text(final=True)
                    self._end_line()
                    self.src, self.line = fence, ""
                    self._open_code(fence)
                    return
                self._text(final=True)
                self._end_line()
                return
            if self.code is not None:
                self._code_line()
                return
            if self.maths is not None:
                self._maths_line()
                return
            if not self.behind:
                if self.table is not None:
                    if self.src.lstrip()[:1] == "|":
                        self._table_row()
                        return
                    self._end_table()
                if self.header is not None:
                    aligns = _TABLE_RULE.fullmatch(self.src) and _cells(self.src)
                    if aligns and len(aligns) == len(_cells(self.header)):
                        self._begin_table(aligns)
                        return
                    self._no_table()
            if not self._begin(whole=True):
                return

    # -- what a line is --

    def _begin(self, whole: bool) -> bool:
        """Find out what begins here. False once there is nothing left to do with it for now."""
        bare = self.src.lstrip()
        spread = self.src.expandtabs(4)
        indent = len(spread) - len(spread.lstrip())
        if not bare:
            if whole:
                self._blank()
            return False
        if not whole and (_OPEN.fullmatch(bare) or _WHOLE.match(bare)):
            return False
        if not self.behind and "<plan>".startswith(bare[:6].lower()):
            if len(bare) < 6 and not whole:
                return False
            if len(bare) >= 6:
                self.plan, self.src = bare[6:] + "\n" * whole, ""
                return False
        if not self.behind:
            self.deep, self.style = 0, ()
        if bare[0] == ">" and self.behind != "item":
            self._took(len(self.src) - len(bare) + 1 + bare[1:2].isspace())
            self.deep, self.behind = self.deep + 1, "quote"
            return True
        if self.deep != self.quotes and self.behind != "item":
            self.quotes, self.items, self.after_text = self.deep, [], False
        if _FENCE.fullmatch(bare):
            self._place(indent)
            self._open_code(self.src)
            return False
        if whole and _RULE.fullmatch(bare):
            self._place(indent)
            room = max(3, self.rows.width() - self._margin_width())
            self.rows.raw(self.paint(("rule",), "─" * room), room)
            self._end_line(text=False)
            return False
        heading = _HEADING.fullmatch(bare) if whole else None
        if heading:
            self._place(indent)
            self.rows.put(inline(heading.group(2), (f"h{min(len(heading.group(1)), 3)}",))[0])
            self._end_line(text=False)
            return False
        if bare.startswith(("\\[", "$$")) and not self.behind:
            self._place(indent)
            self.maths = []
            self._maths_line()
            return False
        if whole and bare[0] == "|" and not self.behind:
            self.header = self.src
            return False
        item = _ITEM.match(bare)
        # A number begins a list anywhere but in the middle of a sentence: "in\n1984. Then".
        if item and self.after_text and not self.items and item.group(1)[0].isdigit():
            item = item if item.group(1)[:-1] == "1" else None
        if item and (whole or item.end() < len(bare)):
            if not whole and _TASK_BEGUN.fullmatch(bare, item.end()):
                return False
            self._item(item, len(self.src) - len(bare), indent)
            return True
        self._place(indent, goes_on=bare[0].islower())
        self.behind, self.in_text = "", True
        return True

    def _margin(self, columns: int) -> list[Piece]:
        rails: list[Piece] = [(("rail",), "│ ")] * self.quotes
        return [*rails, ((), " " * columns)] if columns else rails

    def _margin_width(self) -> int:
        return text_width(self.rows.base) + sum(text_width(text) for _s, text in self.rows.margin)

    def _place(self, indent: int, goes_on: bool = False) -> None:
        """Set the margin of something that is `indent` columns in: below which item it stands."""
        if self.quotes and self.behind != "item":
            self.style = ("quote",)
        if self.behind == "item":
            return  # beside the marker, which has set it
        # A sentence that goes on below its item stays with it, however little it is moved in.
        if not (goes_on and self.after_text):
            self._leave_items(indent)
        self.rows.margin = self._margin(self.items[-1].text if self.items else 0)

    def _leave_items(self, indent: int) -> None:
        while self.items and indent <= self.items[-1].source + 1:
            self.items.pop()

    def _item(self, item: re.Match, before: int, indent: int) -> None:
        if self.behind == "item":  # "- - x"
            indent = self.items[-1].source + 2
        else:
            self._leave_items(indent)
        out = self.items[-1].text if self.items else 0
        self._took(before + item.end())
        marker = item.group(1) if item.group(1)[0].isdigit() else "•"
        task = _TASK.match(self.src)
        if task:
            marker = "[ ]" if task.group(1) == " " else "[x]"
            self._took(task.end())
        lead = self.rows.lead if self.behind == "item" and self.rows.lead else self._margin(out)
        self.rows.lead = [*lead, (("marker",), marker + " ")]
        self.items.append(_Item(indent, out + len(marker) + 1))
        self.rows.margin = self._margin(self.items[-1].text)
        self.style = ("quote",) if self.quotes else ()
        self.behind = "item"

    def _blank(self) -> None:
        if self.behind == "item":  # "- " with nothing behind it
            self._end_line()
            return
        rail = (
            self.rows.painted(self._margin(0)) if self.behind and self.deep == self.quotes else ""
        )
        self.behind, self.after_text = "", False
        self.rows.space((self.rows.base + rail).rstrip() if rail else "")

    def _end_line(self, text: bool = True) -> None:
        self.rows.end()
        self.in_text, self.behind, self.after_text = False, "", text

    # -- code --

    def _open_code(self, line: str) -> None:
        fence = _FENCE.fullmatch(line)
        if fence is None:
            return
        if fence.group(3).lower() == "hud":
            self.card, self.behind = "", ""
            return
        code = _Code(len(fence.group(1)), fence.group(2), fence.group(3), self.quotes)
        if fence.group(2) == "```" and fence.group(3).lower() in ("", "json"):
            self.card, self.maybe, self.behind = "", code, ""
            return
        self._begin_code(code)

    def _begin_code(self, code: _Code) -> None:
        self.code = code
        self.code_lines, self.code_col, self.nested = [], 0, 1
        self.behind = ""

    def _code_start(self) -> str:
        """The code of this line, without the quote and the margin that it stands in."""
        assert self.code is not None
        line = self.src
        if not self.line:
            for _ in range(self.code.quotes):
                line = re.sub(r"^\s*>\s?", "", line)
            line = line[min(self.code.indent, len(line) - len(line.lstrip(" "))) :]
        return line

    def _code_part(self) -> None:
        assert self.code is not None
        line = self._code_start()
        if not self.line and (not line.strip(" `~>") or line.lstrip()[:1] in "`~>"):
            return  # may be the end of the code
        if self.highlight and self.code.lang:
            return
        ready = line.split("`")[0].rstrip()  # a fence can also stand at the end of the last line
        if ready:
            self._code_put(ready)
            self.line += ready
            self.src = line[len(ready) :]

    def _code_line(self) -> None:
        assert self.code is not None
        line, fresh = self._code_start(), not self.line
        full = self.line + line
        fence = _FENCE.fullmatch(full) if fresh else None
        if fence and fence.group(2).startswith(self.code.fence):
            if not fence.group(3):
                self.nested -= 1
                if not self.nested:
                    self._end_code()
                    return
            elif self.code.lang.lower() in {"md", "markdown"}:
                self.nested += 1  # a Markdown file shown as code has fences of its own
        glued = None if fence else _GLUED_END.fullmatch(full)
        over = glued and glued.group(2).startswith(self.code.fence)
        if glued and over:
            line = glued.group(1)[len(self.line) :]
            full = glued.group(1)
        self.code_lines.append(full)
        coloured = None
        if fresh and self.highlight and self.code.lang:
            coloured = self.highlight("\n".join(self.code_lines), self.code.lang)
        if coloured and len(coloured) == len(self.code_lines):
            self._code_put_coloured(coloured[-1])
        else:
            self._code_put(line)
        self.rows.start()  # an empty line of code has its rail, too
        self.rows.end()
        self.code_col = 0
        if over:
            self._end_code()

    def _code_row(self) -> int:
        """Make sure of a row to put code on, and say how much still fits there."""
        if not self.rows.begun:
            margin, lead = self.rows.margin, self.rows.lead
            rail: Piece = (("code_rail",), "│ ")
            self.rows.margin, self.rows.lead = [*margin, rail], [*lead, rail] if lead else None
            self.rows.start()
            self.rows.margin = margin
        return self.rows.width() - self.rows.col

    def _code_put(self, text: str) -> None:
        room, run = self._code_row(), ""
        for char in text:
            if char == "\t":
                char = " " * (4 - self.code_col % 4)
            size = text_width(char)
            if text_width(run) + size > room and (run or not self.rows.empty):
                self._code_run(run)
                self.rows.end()
                room, run = self._code_row(), ""
            run += char
            self.code_col += size
        self._code_run(run)

    def _code_run(self, run: str) -> None:
        if run:
            self.rows.raw(self.paint(("code_line",), run), text_width(run))

    def _code_put_coloured(self, line: str) -> None:
        for number, part in enumerate(split_styled(line.expandtabs(4), max(1, self._code_row()))):
            if number:
                self.rows.end()
                self._code_row()
            self.rows.raw(part, text_width(part))

    def _end_code(self) -> None:
        self.code, self.after_text, self.rows.lead = None, False, None

    # -- maths on lines of its own --

    def _maths_line(self) -> None:
        assert self.maths is not None
        self.maths.append(self.src.strip())
        text = "\n".join(self.maths)
        end = "$$" if text.startswith("$$") else "\\]"
        if len(text) > 3 and text.endswith(end):
            self.maths = None
            for line in tex(text[2:-2]).split("\n"):
                self.rows.put([(("tex",), line.strip())])
                self._end_line(text=False)
        elif not self.src.strip() or end in text[2:]:
            self._end_maths()

    def _end_maths(self) -> None:
        """It was none, or it never ended: shown as it is written."""
        lines, self.maths = self.maths or [], None
        for line in lines:
            if line:
                self.rows.put(inline(line)[0])
                self._end_line()
            else:
                self._blank()

    # -- tables --

    def _no_table(self) -> None:
        """The line that could have been a table's first was only text that begins with a "|"."""
        line, self.header = self.header or "", None
        rest, self.src, self.line = self.src, line.strip(), ""
        self._place(len(line) - len(line.lstrip()))
        self._text(final=True)
        self._end_line()
        self.src, self.line = rest, ""

    def _begin_table(self, rule: list[str]) -> None:
        aligns = [
            ("center" if cell.startswith(":") else "right") if cell.endswith(":") else ""
            for cell in rule
        ]
        header, self.header = self.header or "", None
        self._place(len(header) - len(header.lstrip()))
        self.table = _Grid(_cells(header), aligns, self.paint)
        self.drawn, self.widths, self.tall, self.frozen = [], [], False, False
        if self.height:
            self._draw_table()

    def _table_row(self) -> None:
        assert self.table is not None
        self.table.add(_cells(self.src))
        if self.height:
            self._draw_table()

    def _draw_table(self) -> None:
        """Bring the table on the screen up to date, from the first of its lines that changed."""
        assert self.table is not None
        grid, room = self.table, max(1, self.rows.width() - self._margin_width())
        lines, widths, tall = grid.lines(room)
        same = 0
        while same < min(len(lines), len(self.drawn)) and lines[same] == self.drawn[same]:
            same += 1
        up = len(self.drawn) - same
        if self.frozen or (up and (up >= self.height or room != self.table_room)):
            # Its beginning has left the screen, or the window was resized under it: what is
            # there stays, and only the last row comes below it.
            self.frozen, up = True, 0
            last = len(grid.cells) - 1
            if widths and (self.widths or not self.drawn):
                row = grid.row(last, widths)
                tall = len(row) > 1
                ruled = widths != self.widths or self.tall or tall
                row = [grid.rule(widths), *row] if ruled else row
            else:
                row, widths = grid.listed(last, room), []
            lines, same = [*self.drawn, *row], len(self.drawn)
        self.widths, self.tall, self.table_room = widths, tall, room
        if not self.drawn and lines:
            self.rows.start()
            self.table_prefix = (
                self.rows.prefix,
                self.rows.base + self.rows.painted(self.rows.margin),
            )
        elif up:
            # The way back up, from the end of the last line.
            self.rows.out.append(f"\x1b[{up - 1}A" if up > 1 else "")
        for number in range(same, max(len(lines), len(self.drawn))):
            line = lines[number] if number < len(lines) else ""
            if number < len(lines):
                prefix = self.table_prefix[number > 0]
                line = prefix + line if line else prefix.rstrip()
            if number < len(self.drawn):
                self.rows.out.append(("" if number == same else "\n") + "\r\x1b[2K" + line)
            else:
                self.rows.out.append("\n" + line if number else lines[0])
        if len(lines) < len(self.drawn):
            self.rows.out.append(f"\x1b[{len(self.drawn) - len(lines)}A")  # it became shorter
        self.rows.begun = True
        self.rows.end()
        self.drawn = lines

    def _end_table(self) -> None:
        if self.header is not None:
            self._no_table()
        if self.table is not None:
            if not self.height:
                self._draw_table()
            self.table, self.after_text = None, False


class Plain:
    """Text that is not Markdown, like what a model thinks: its lines as they are."""

    def __init__(
        self,
        paint: Paint,
        width: Callable[[], int],
        *,
        first: str = "",
        base: str = "",
        columns: Callable[[], int] | None = None,
    ) -> None:
        self.rows = _Rows(paint, width, first, base, columns)
        self.src = ""  # the beginning of a line, until it is known how far in it is
        self.begun = False

    def feed(self, text: str) -> str:
        for number, part in enumerate(text.split("\n")):
            if number:
                self._end_line()
            self.src += part
            bare = self.src.lstrip()
            if not bare:
                continue
            if not self.begun:
                spread = self.src.expandtabs(4)
                indent = len(spread) - len(spread.lstrip())
                self.rows.margin = [((), " " * min(indent, 12))]
                self.src, self.begun = bare, True
            self.rows.put([(("plain",), self.src)])
            self.src = ""
        return self.rows.take()

    def close(self) -> str:
        self._end_line()
        return self.rows.take()

    def _end_line(self) -> None:
        if self.begun:
            self.rows.end()
        else:
            self.rows.space()
        self.src, self.begun = "", False


def split_styled(text: str, room: int) -> list[str]:
    """Cut text with colours in it into rows of `room` columns, each with its colours."""
    if room <= 0:
        return [""]
    rows, row, used, active = [], "", 0, ""
    at = 0
    while at < len(text):
        code = _SGR.match(text, at)
        if code:
            row += code.group()
            active = "" if re.search(r"(?:\[|;)0?(?:;|m)", code.group()) else active + code.group()
            at = code.end()
            continue
        size = char_width(text[at])
        if used and used + size > room:
            rows.append(row + ("\x1b[0m" if active else ""))
            row, used = active, 0
        row += text[at]
        used += size
        at += 1
    return [*rows, row] if row or not rows else rows
