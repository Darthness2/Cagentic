"""What a web page says, as text a model can read.

`web_fetch` used to hand over a page's source and cut it at 16,000 characters. On most pages that
is not even the end of the scripts at the top: of 82 real articles the model got not one sentence
of 61, and then "summarised" them. So a page is read the way a person reads it: the menus, the
cookie notice, the comments and the "read next" lists are set aside, and what is left comes as
plain text with its headings, lists, tables and code.

Which part is the article is a guess (`_article`), in the spirit of Mozilla's Readability: the
smallest part of the page that holds most of its prose. A page without prose (a list of headlines,
a shop, a search result) is a list of links, so there everything is kept, with its addresses.

This is a leaf: it knows nothing of requests, tools or settings, and it imports `text_files` only.
"""

from __future__ import annotations

import codecs
import json
import re
from html.parser import HTMLParser
from typing import Any, NamedTuple
from urllib.parse import urljoin, urlsplit

from . import text_files


class Page(NamedTuple):
    title: str
    text: str
    published: str = ""  # the day it says it is from
    whole: bool = True  # False: menus, comments and the like were left out of `text`
    empty: str = ""  # why there is next to nothing to read, when there is
    leads_to: str = ""  # the address it sends its readers on to by itself
    about: str = ""  # what it says it is about, in a sentence


# ---------------------------------------------------------------- letters ----

# What browsers take these names for (the WHATWG list). Servers say "iso-8859-1" for pages that
# hold curly quotes and euro signs, which only Windows' own version of it has.
_CODECS = {
    **dict.fromkeys(("iso8859-1", "latin-1", "ascii"), "cp1252"),
    "iso8859-9": "cp1254",
    "iso8859-11": "cp874",
    "tis-620": "cp874",
    **dict.fromkeys(("gb2312", "gbk"), "gb18030"),
    "shift_jis": "cp932",
    "euc_kr": "cp949",
    "big5": "big5hkscs",
}
# Written with plain letters only, so they pass for UTF-8 and come out as noise.
_SEVEN_BIT = ("iso2022", "utf-7", "hz")
_IN_PAGE_RX = re.compile(
    rb"""<meta[^>]{0,200}?charset\s*=\s*["']?\s*([\w.:-]+)|<\?xml[^>]{0,100}?encoding\s*=\s*["']([\w.:-]+)""",
    re.IGNORECASE,
)


def decode(data: bytes, content_type: str = "") -> str:
    """The text of a page or file. `content_type` is what the server called it.

    `requests` takes a page for ISO-8859-1 when the server doesn't say, although nearly all of
    those are UTF-8 and say so themselves: every Turkish or German one came out as "Ä±" and "Ã¼".
    """
    names = re.findall(r"charset\s*=\s*[\"']?([\w.:-]+)", content_type, re.IGNORECASE)
    names += [a or b for a, b in _IN_PAGE_RX.findall(data[:4096])]
    codec = next((c for c in map(_codec, names) if c), "")
    if codec.startswith(_SEVEN_BIT) or (codec.startswith("utf-16") and b"\0" in data[:200]):
        return data.decode(codec, "replace")
    try:
        # What reads as UTF-8 is UTF-8, whatever the server says. Not final: the download may
        # have ended in the middle of a letter.
        return codecs.getincrementaldecoder("utf-8-sig")().decode(data)
    except UnicodeDecodeError:
        if codec and not codec.startswith("utf"):
            return data.decode(codec, "replace")
        return text_files.decode(data)


def _codec(name: str | bytes) -> str:
    try:
        found = codecs.lookup(name if isinstance(name, str) else name.decode("ascii")).name
    except (LookupError, ValueError):
        return ""
    return _CODECS.get(found, found)


# ------------------------------------------------------------------- tree ----


class Node:
    __slots__ = ("tag", "attrs", "kids", "up", "shown", "size", "linked", "prose")

    def __init__(self, tag: str, attrs: dict[str, str], up: Node | None) -> None:
        self.tag, self.attrs, self.up = tag, attrs, up
        self.kids: list[Node | str] = []
        self.shown = self.kids  # those of them that are to be read
        self.size = self.linked = 0  # characters of text, and how many of them are in links
        self.prose = 0.0


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_VOID = _words("area base br col embed hr img input link meta param source track wbr")
# Never part of what a page says: programs, drawings, players, and the controls of a form.
_SKIP = _words(
    "script style noscript template svg iframe object canvas video audio select button textarea "
    "datalist map"
)
_COPY_RX = re.compile(r"copy|clipboard", re.IGNORECASE)
_BLOCK = _words(
    "address article aside blockquote body caption center dd details dialog div dl dt fieldset "
    "figcaption figure footer form h1 h2 h3 h4 h5 h6 header hgroup hr li main menu nav ol p pre "
    "search section summary table tbody td tfoot th thead tr ul"
)
_HEADINGS = _words("h1 h2 h3 h4 h5 h6")
# Tags whose closing half may be left out: what each one ends, and how far up to look for it.
_ENDS = {
    "li": (_words("li"), _words("ul ol menu")),
    **dict.fromkeys(("dt", "dd"), (_words("dt dd"), _words("dl"))),
    **dict.fromkeys(("td", "th"), (_words("td th"), _words("tr table"))),
    "tr": (_words("tr"), _words("table")),
    **dict.fromkeys(("tbody", "thead", "tfoot"), (_words("tbody thead tfoot"), _words("table"))),
}
_CELLS = _words("td th table caption")
# Deeper than any page is meant to be; what comes below is taken as lying at this depth.
_DEEPEST = 250


class Tree(HTMLParser):
    """The page as nodes, with the parts nobody sees already left out."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = self._at = Node("body", {}, None)
        self._depth = 0
        self._skipping = ""  # the tag we are inside of and dropping, and how often it is nested
        self._nested = 0
        self._data: list[str] | None = None  # the text of a <title> or a data <script>
        self.title = ""
        self.meta: dict[str, str] = {}
        self.data: list[str] = []
        self.base = ""
        self.scripts = 0
        self.unscripted: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipping:
            self._nested += tag == self._skipping
            return
        named = {k: v or "" for k, v in attrs}
        if tag in _SKIP and not self._is_read(tag, named):
            self._skipping, self._nested = tag, 1
            self.scripts += tag == "script"
            if tag == "script" and "ld+json" in named.get("type", ""):
                self._data = []
            return
        if tag == "title" and not self.title:
            self._skipping, self._nested, self._data = tag, 1, []
            return
        if tag == "meta":
            names = map(named.get, ("property", "name", "itemprop", "http-equiv"))
            name = next(filter(None, names), "")
            self.meta.setdefault(name.lower(), named.get("content", "").strip())
            return
        if tag == "base":
            self.base = self.base or named.get("href", "")
            return
        if tag in ("html", "body", "head"):
            return
        if tag in _BLOCK:
            self._close(("p",), _CELLS)
        if tag in _ENDS:
            self._close(*_ENDS[tag])
        node = Node(tag, named, self._at)
        self._at.kids.append(node)
        if tag not in _VOID and self._depth < _DEEPEST:
            self._at = node
            self._depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # "<div/>" opens a div in HTML; only inside a drawing, which is skipped, does it close.
        if not (self._skipping and tag == self._skipping):
            self.handle_starttag(tag, attrs)
        if tag in ("svg", "iframe", "canvas", "template") and self._skipping == tag:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            if tag == self._skipping:
                self._nested -= 1
                if not self._nested:
                    self._ended(tag)
            return
        if tag == "br":  # "</br>", which browsers take for a line break too
            self._at.kids.append(Node("br", {}, self._at))
        elif tag not in _VOID:
            self._close((tag,), _words("table") if tag not in _CELLS else frozenset())

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self._at.kids.append(data)
        elif self._data is not None:
            self._data.append(data)
        elif self._skipping == "noscript":
            self.unscripted.append(data)

    def unknown_decl(self, data: str) -> None:
        pass  # "<![CDATA[" in a page that is really XML

    def _ended(self, tag: str) -> None:
        text = "".join(self._data or ())
        if tag == "title":
            self.title = " ".join(text.split())
        elif text:
            self.data.append(text)
        self._skipping, self._data = "", None

    def _is_read(self, tag: str, named: dict[str, str]) -> bool:
        if tag == "template":
            return "shadowrootmode" in named
        # A name in the middle of code that explains itself under the mouse is a button on
        # nodejs.org and others: "const {  } = ('node:http');" was all a model got to read.
        node: Node | None = self._at if tag == "button" else None
        while node is not None and node.tag != "code":
            node = node.up
        return node is not None and not _COPY_RX.search(" ".join(named.values()))

    def _close(self, tags: Any, stop: frozenset[str]) -> None:
        """End the nearest open element that is one of `tags`, unless one of `stop` is nearer."""
        node: Node | None = self._at
        depth = self._depth
        while node is not None and node.up is not None:
            if node.tag in tags:
                self._at, self._depth = node.up, depth - 1
                return
            if node.tag in stop:
                return
            node, depth = node.up, depth - 1


def parse(source: str) -> Tree:
    tree = Tree()
    try:
        tree.feed(source)
        tree.close()
    except (AssertionError, ValueError):  # what the parser says to markup it can't make sense of
        pass
    return tree


# ----------------------------------------------------------- the article ----

# Names that pages give to what surrounds an article, and the ones that say it is the article after
# all ("content-header"). Readability's lists, grown by today's cookie and newsletter boxes.
_AROUND_RX = re.compile(
    r"-ad-|ai2html|ad-?break|ad-?unit|advert|agegate|banner|breadcrumb|combx|community|consent|"
    r"cookie|cover-wrap|extra|footer|gdpr|header|legends|menu|modal|nav(?:bar|igation|box)|"
    r"editsection|newsletter|noprint|outbrain|pager|pagination|paywall|popup|promo|recirc|recommend|related|"
    r"remark|\brss\b|\bshar(?:e|ing)\b|share-?(?:bar|button|link|tool)|shoutbox|sidebar|skyscraper|social|sponsor|subscribe|supplemental|"
    r"taboola|toolbar|trending",
    re.IGNORECASE,
)
_WITHIN_RX = re.compile(r"and|article|body|column|content|main|mathjax|shadow", re.IGNORECASE)
# What readers wrote below it. Often more than the article, and whatever else the name says.
_COMMENTS_RX = re.compile(r"comments?\b|comment[-_]|commentlist|disqus|replies", re.IGNORECASE)
_AROUND_TAGS = _words("nav footer aside menu dialog search")
_AROUND_ROLES = _words(
    "alert alertdialog banner complementary contentinfo dialog menu menubar navigation search "
    "tablist toolbar"
)
_UNSEEN_RX = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_COMMA_RX = re.compile("[,\u060c\u3001\uff0c;:]")

# A page that gives this many characters of prose has an article.
_ENOUGH = 400
# How much of a page's prose its article holds, at least.
_MOST = 0.75
# The same for the one part that is marked as the article: the rest may be other headlines.
_NAMED = 0.3


def _names(node: Node) -> str:
    """What the page's own code calls this part."""
    if not node.attrs or node.tag in ("a", "article", "main", "table", "pre", "code"):
        return ""
    names = node.attrs.get("class", "")
    # The id of a section in a manual is its heading: "example-1-amend-a-shared-changeset".
    if node.tag != "section" and "section" not in names:
        names += " " + node.attrs.get("id", "")
    return names


def _beside(node: Node) -> bool:
    return node.tag in _AROUND_TAGS or node.attrs.get("role") in _AROUND_ROLES


def _around(node: Node) -> bool:
    """Whether it is called a menu, a cookie notice, a share bar."""
    names = _names(node)
    return node.tag == "form" or (bool(_AROUND_RX.search(names)) and not _WITHIN_RX.search(names))


def _unseen(node: Node) -> bool:
    attrs = node.attrs
    return bool(attrs) and (
        "hidden" in attrs
        or attrs.get("aria-hidden") == "true"
        or bool(_UNSEEN_RX.search(attrs.get("style", "")))
    )


def _weigh(node: Node, leave_out: Any, linked: bool = False) -> tuple[int, int]:
    """Count the text of `node`, without the parts that `leave_out` names. Returns the characters
    and commas that stand directly in it, not in a block of their own."""
    own = commas = 0
    node.size = node.linked = 0
    node.prose = 0.0
    node.shown = []
    linked = linked or node.tag == "a"
    for kid in node.kids:
        if isinstance(kid, str):
            size = len(kid) - kid.count(" ") if kid.strip() else 0
            node.size += size
            node.linked += size if linked else 0
            own += size
            commas += len(_COMMA_RX.findall(kid)) if size > 1 else 0
        elif leave_out(kid):
            continue
        else:
            inner, inner_commas = _weigh(kid, leave_out, linked)
            node.size += kid.size
            node.linked += kid.linked
            node.prose += kid.prose
            if kid.tag not in _BLOCK:
                own, commas = own + inner, commas + inner_commas
        node.shown.append(kid)
    if node.tag in _BLOCK and own >= 25 and node.linked * 2 < node.size:
        node.prose += 1 + commas + min(own / 100, 3)
    return own, commas


def _headline(root: Node, title: str) -> set[int]:
    """The parts of the page that hold its own headline: the first <h1> that the title repeats."""
    told = re.sub(r"\W+", "", title).lower()
    todo = [root]
    while todo:
        node = todo.pop()
        if node.tag == "h1":
            text = re.sub(r"\W+", "", text_of(node)).lower()
            if len(text) > 7 and (text in told or (len(told) > 7 and told in text)):
                above: set[int] = set()
                up: Node | None = node
                while up is not None:
                    above.add(id(up))
                    up = up.up
                return above
        todo.extend(kid for kid in reversed(node.kids) if isinstance(kid, Node))
    return set()


def _article(root: Node) -> Node:
    """The smallest part of the page that holds most of its prose, or the one part that the page
    itself calls its article."""
    named = _called_article(root)
    at = named[0] if len(named) == 1 and named[0].prose >= root.prose * _NAMED else root
    while True:
        inner = [kid for kid in at.shown if isinstance(kid, Node) and kid.prose]
        best = max(inner, key=lambda kid: kid.prose, default=None)
        if best is None or best.tag not in _BLOCK or best.prose < root.prose * _MOST:
            return at
        # An article in several pieces: "story-body", an advertisement, "story-body".
        name = best.attrs.get("class")
        if name and any(k is not best and k.attrs.get("class") == name for k in inner):
            return at
        at = best


def _called_article(node: Node) -> list[Node]:
    found = []
    for kid in node.shown:
        if isinstance(kid, Node) and kid.prose:
            if kid.tag == "article" or kid.attrs.get("itemprop") == "articleBody":
                found.append(kid)
            else:
                found += _called_article(kid)
    return found


def _of_links(node: Node) -> bool:
    """A row of short links between the paragraphs: tags, "share", the table of contents. A list
    of long ones is the news of a week, or the fixes of a release."""
    if node.tag not in ("ul", "ol", "div", "section", "dl") or node.prose:
        return False
    if not node.size or node.linked < node.size * 0.7:
        return False
    links = _links(node)
    return node.linked < 20 * len(links) or all(
        link.attrs.get("href", "").startswith("#") for link in links
    )


def _links(node: Node) -> list[Node]:
    found = []
    for kid in node.shown:
        if isinstance(kid, Node):
            found += [kid] if kid.tag == "a" else _links(kid)
    return found


# ------------------------------------------------------------------ text ----

_FORMULA_RX = re.compile(r"math|latex|\btex\b", re.IGNORECASE)
# Marks beside a heading or a sentence that lead to itself or to a footnote: "¶", "[12]", "edit".
_MARK_RX = re.compile(r"\W*(?:\w{1,3}|edit|link|permalink)?\W*", re.IGNORECASE)


# "Donau\xaddampf\xadschiff": where a word may be broken. A model reads each half on its own.
_UNSEEN_LETTERS = dict.fromkeys(map(ord, "\xad\u200b\u2060\ufeff"))


class _Writer:
    def __init__(self, base: str, links: bool) -> None:
        self.base, self.links = base, links
        self.shown: set[str] = set()
        self.counted: dict[int, int] = {}  # the next number of each numbered list
        self.out: list[str] = []
        self.line: list[str] = []
        self.before = ""  # what the next line begins with: "- ", "## "
        self.margin = ""  # what every line begins with: the indent of a list, "> "
        self.gap = False

    def flush(self, gap: bool = False) -> None:
        """End the line, if there is one; `gap` asks for an empty one before the next."""
        text = "".join(self.line).translate(_UNSEEN_LETTERS)
        rows = [" ".join(row.split()) for row in text.split("\n")]
        self.line = []
        for row in rows:
            if row:
                self._put(self.before + row)
                self.before = " " * len(self.before) if self.before.strip(" #") else ""
        self.gap = self.gap or gap

    def _put(self, row: str) -> None:
        if self.gap and self.out:
            self.out.append(self.margin.rstrip())
        self.gap = False
        self.out.append((self.margin + row).rstrip())

    def write(self, node: Node, tidy: bool) -> None:
        for kid in node.shown:
            if isinstance(kid, str):
                self.line.append(kid.replace("\n", " "))
            elif not (tidy and _of_links(kid)):
                self.element(kid, tidy)

    def element(self, node: Node, tidy: bool) -> None:
        tag = node.tag
        if tag == "br":
            self.line.append("\n")
        elif tag == "math" or tag == "img":
            self.line.append(_formula(node))
        elif tag == "a":
            self.link(node, tidy)
        elif tag == "pre":
            self.code(node)
        elif tag == "code" or tag == "kbd":
            text = " ".join(text_of(node).split())
            self.line.append(f"`{text}`" if text and "`" not in text else text)
        elif tag not in _BLOCK:
            self.write(node, tidy)
        elif tag in _HEADINGS:
            self.flush(gap=True)
            self.before = "#" * int(tag[1]) + " "
            self.write(node, tidy)
            self.flush(gap=True)
            self.before = ""
        elif tag == "table" and (rows := _rows(node)):
            self.flush(gap=True)
            for row in rows:
                cells = [self.cell(cell, tidy) for cell in row]
                if any(cells):
                    self._put(" | ".join(cells))
            self.gap = True
        elif tag in ("li", "dd", "blockquote"):
            self.item(node, tidy)
        else:
            close = tag in ("dt", "tr", "td", "th", "caption", "summary")
            self.flush(gap=not close and not self.margin.strip(" "))
            self.write(node, tidy)
            self.flush(gap=not close)

    def item(self, node: Node, tidy: bool) -> None:
        self.flush(gap=node.tag == "blockquote")
        margin, before = self.margin, self.before
        if node.tag == "li":
            self.margin = margin + "  " if _inside_item(node) else margin
            self.before = "- "
            if node.up is not None and node.up.tag == "ol":
                first = node.up.attrs.get("start", "")
                number = self.counted.get(id(node.up), int(first) if first.isdecimal() else 1)
                self.before = f"{number}. "
                self.counted[id(node.up)] = number + 1
        else:
            self.margin = margin + ("> " if node.tag == "blockquote" else "  ")
            self.before = ""
        self.gap = self.gap and node.tag == "blockquote" or (self.gap and _first(node))
        self.write(node, tidy)
        self.flush()
        self.margin, self.before = margin, "" if before.strip() else before
        self.gap = node.tag == "blockquote"

    def code(self, node: Node) -> None:
        text = text_of(node, breaks=True).strip("\n").expandtabs(4)
        self.flush(gap=True)
        if text.strip():
            self._put("```")
            self.out.extend((self.margin + row).rstrip() for row in text.split("\n"))
            self.out.append(self.margin + "```")
            self.gap = True

    def cell(self, node: Node, tidy: bool) -> str:
        inner = _Writer(self.base, self.links)
        inner.shown = self.shown
        inner.write(node, tidy)
        inner.flush()
        return " ".join(row.strip() for row in inner.out if row.strip())

    def link(self, node: Node, tidy: bool) -> None:
        href = node.attrs.get("href", "").strip()
        text = " ".join(text_of(node).split())
        if href.startswith("#") and _MARK_RX.fullmatch(text):
            return
        address = href.partition(":")[2].partition("?")[0]
        if href.lower().startswith(("mailto:", "tel:")):
            self.line.append(text if address in text else f"{text} ({address})")
            return
        if any(isinstance(kid, Node) and _holds_block(kid) for kid in node.kids):
            self.write(node, tidy)  # a whole card that is one link
            href = href if self.links else ""
            if href and (url := self._address(href)):
                self.line.append(f" <{url}>")
            return
        if self.links and text and (url := self._address(href)):
            self.line.append(f"[{text}]({url})")
            return
        self.write(node, tidy)

    def _address(self, href: str) -> str:
        """The full address, the first time it comes up. A headline, its picture and its "read
        more" all lead to one page, and an address costs a small model as much as a sentence."""
        if not href or href.startswith("#"):
            return ""
        try:
            url = urljoin(self.base, href)
            scheme = urlsplit(url).scheme
        except ValueError:
            return ""
        if scheme not in ("http", "https") or url in self.shown:
            return ""
        self.shown.add(url)
        return url.replace(" ", "%20").replace(")", "%29").replace("(", "%28")


def _formula(node: Node) -> str:
    """A formula as it was typed (LaTeX), of which a page shows a picture or a hundred little
    boxes. Any other picture says nothing here."""
    typed = node.attrs.get("alttext", "")
    if node.tag == "img":
        kind = node.attrs.get("class", "")
        typed = node.attrs.get("alt", "") if _FORMULA_RX.search(kind) else ""
    else:
        todo = list(node.kids)
        while todo and not typed:
            kid = todo.pop()
            if isinstance(kid, Node):
                typed = text_of(kid) if kid.tag == "annotation" else ""
                todo += kid.kids
        typed = typed or text_of(node)
    typed = typed.strip().removeprefix("{\\displaystyle").strip()
    return typed[:-1].strip() if typed.count("}") > typed.count("{") else typed


def _first(node: Node) -> bool:
    kids = node.up.shown if node.up is not None else []
    return next((k for k in kids if isinstance(k, Node)), None) is node


def _inside_item(node: Node) -> bool:
    up = node.up.up if node.up is not None else None
    while up is not None:
        if up.tag in ("li", "dd"):
            return True
        up = up.up
    return False


def _holds_block(node: Node) -> bool:
    return node.tag in _BLOCK or any(
        isinstance(kid, Node) and _holds_block(kid) for kid in node.kids
    )


def text_of(node: Node, breaks: bool = False) -> str:
    out = []
    for kid in node.shown:
        if isinstance(kid, str):
            out.append(kid)
        elif kid.tag == "br":
            out.append("\n")
        else:
            out.append(text_of(kid, breaks))
            if breaks and kid.tag in _BLOCK:
                out.append("\n")
    return "".join(out)


def _rows(table: Node) -> list[list[Node]]:
    """The rows of a table with data in it, or [] for one that only lays the page out."""
    rows: list[list[Node]] = []

    def collect(node: Node) -> bool:
        for kid in node.shown:
            if not isinstance(kid, Node):
                continue
            if kid.tag == "tr":
                rows.append([c for c in kid.shown if isinstance(c, Node) and c.tag in ("td", "th")])
            elif kid.tag in ("thead", "tbody", "tfoot") and not collect(kid):
                return False
        return True

    collect(table)
    cells = [cell for row in rows for cell in row]
    if len(rows) < 2 or max(map(len, rows)) < 2 or any(_holds_table(cell) for cell in cells):
        return []
    # Data is short. A page laid out as a table has whole sections in its cells.
    longest = max(cell.size for cell in cells)
    return rows if longest < 1000 else []


def _holds_table(node: Node) -> bool:
    return any(
        isinstance(kid, Node) and (kid.tag == "table" or _holds_table(kid)) for kid in node.kids
    )


# ------------------------------------------------------------------ page ----


def read(source: str, url: str, everything: bool = False) -> Page:
    """What the page at `url` says: its article, or with `everything` all that stands on it."""
    tree = parse(source)
    base = urljoin(url, tree.base) if tree.base else url
    facts = _facts(tree.data)
    title = tree.title or tree.meta.get("og:title", "") or facts.get("headline", "")
    day = _day(
        tree.meta.get("article:published_time")
        or tree.meta.get("datepublished")
        or facts.get("datePublished")
        or tree.meta.get("date")
        or tree.meta.get("dc.date")
        or ""
    )
    root = tree.root
    _weigh(root, lambda kid: False)
    # What holds half of the page's prose, or its headline, is not beside the point whatever it is
    # called: some sites put all of themselves into one <form> or "modal", or show their text only
    # once a script has run.
    big = root.prose / 2 or 1.0
    all_prose = _Sizes(root)
    headline = _headline(root, title)

    def kept(kid: Node) -> bool:
        return all_prose[kid] >= big or id(kid) in headline

    def around(kid: Node) -> bool:
        return (
            _beside(kid)
            or bool(_COMMENTS_RX.search(_names(kid)))
            or (_around(kid) and not kept(kid))
        )

    def unseen(kid: Node) -> bool:
        return _unseen(kid) and not kept(kid)

    if not everything:
        for leave_out in (lambda kid: around(kid) or unseen(kid), unseen):
            _weigh(root, leave_out)
            part = _article(root)
            text = _written(part, base, links=False, tidy=True)
            if part.prose >= 5 and len(text) >= _ENOUGH:
                return Page(title, text, day, whole=False)
    _weigh(root, unseen)
    text = _written(root, base, links=True, tidy=False)
    if len(text) < _ENOUGH and len(facts.get("articleBody", "")) > len(text):
        text = facts["articleBody"]
    onward = _ONWARD_RX.match(tree.meta.get("refresh", ""))
    return Page(
        title,
        text,
        day,
        empty=_why_empty(tree, text),
        leads_to=urljoin(base, onward.group(1).strip()) if onward else "",
        about=tree.meta.get("og:description") or tree.meta.get("description") or "",
    )


# "0; url=https://…": the way a page without a server of its own moves to another address.
_ONWARD_RX = re.compile(r"""\s*[0-5]?\s*[;,]?\s*url\s*=\s*["']?([^"'\s]+)""", re.IGNORECASE)


class _Sizes:
    """How much prose each part of the page holds, as first weighed: weighing anew changes it."""

    def __init__(self, root: Node) -> None:
        self._prose: dict[int, float] = {}
        todo = [root]
        while todo:
            node = todo.pop()
            if node.prose:  # the rest counts as nothing, and there is a lot of it
                self._prose[id(node)] = node.prose
                todo.extend(kid for kid in node.kids if isinstance(kid, Node))

    def __getitem__(self, node: Node) -> float:
        return self._prose.get(id(node), 0.0)


def _written(node: Node, base: str, links: bool, tidy: bool) -> str:
    writer = _Writer(base, links)
    writer.write(node, tidy)
    writer.flush()
    return "\n".join(writer.out).strip()


def _facts(blocks: list[str]) -> dict[str, str]:
    """What the page says about itself for search engines (JSON-LD), the parts we use."""
    found: dict[str, str] = {}

    def look(value: Any, depth: int = 0) -> None:
        if isinstance(value, list) and depth < 6:
            for item in value:
                look(item, depth + 1)
        elif isinstance(value, dict) and depth < 6:
            for key in ("datePublished", "headline", "articleBody"):
                if isinstance(value.get(key), str):
                    found.setdefault(key, value[key].strip())
            look(value.get("@graph"), depth + 1)

    for block in blocks:
        try:
            look(json.loads(block))
        except (ValueError, RecursionError):
            continue
    return found


def _day(value: str) -> str:
    match = re.match(r"\d{4}-\d{2}-\d{2}", value.strip())
    return match.group(0) if match else ""


_NEEDS_SCRIPT_RX = re.compile(r"java\s?script", re.IGNORECASE)


def _why_empty(tree: Tree, text: str) -> str:
    if len(text) >= _ENOUGH:
        return ""
    if _NEEDS_SCRIPT_RX.search(text + "".join(tree.unscripted)) or tree.scripts > 2:
        return "script"
    return "" if text else "nothing"
