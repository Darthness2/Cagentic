"""What the assistant gets from the web: one page (`fetch`) and a search (`search`).

Both answer with one text for the model. A failure begins with "ERROR:" and says in one line what
happened, which the person reads too, in the row under the reply. What the model can do instead
stands on the next line (`WebError`).

- A page may send its reader on to another address, so every hop is checked again: a public one
  must not lead to this computer or the home network (`_check`).
- Every wait has an end, also with a server that sends one letter a second (`_within`) and in a
  network that doesn't know where any site is (`_find`). Stop ends all of them.
- https is checked against what this computer trusts, not only against the list `requests` brings
  along. Antivirus programs, schools and offices read https on its way with a certificate of their
  own, which they add to Windows. Every browser takes it, and here no page and no search worked.
- A search asks DuckDuckGo first. It takes many programs for bots, so Bing is asked when it does,
  and when both refuse the model is told to say so rather than to answer as if it had looked. A
  search service that the person chose (`search_services`) comes before both.

What a page says is `web_text`'s work; PDF and Office files go through `documents`.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import re
import socket
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import parse_qs, unquote, urljoin, urlsplit
from urllib.request import url2pathname

import requests
import urllib3
from requests.utils import requote_uri

from . import __version__, documents, hang_up, web_text
from .fmt import fmt_bytes

if TYPE_CHECKING:  # pragma: no cover
    from .search_services import Chosen

logger = logging.getLogger(__name__)


class WebError(Exception):
    """Why there is nothing to read: a line for the person, and one with a way on for the model."""

    def __init__(self, what: str, instead: str = "") -> None:
        super().__init__(f"{what}\n{instead}" if instead else what)


_SAY_SO = "Nothing was read: tell the person so, and don't answer as if it had been."


# ------------------------------------------------------------- addresses ----

# How long a name is looked up before we ask whether any other can be found.
_PATIENCE = 4.0


class _Lookup:
    """Where a site is, asked on a thread of its own.

    The system finds that out, and nothing can interrupt it: without internet Windows takes ten
    seconds and more over one name. Stop had to wait for that, and in a search twice.
    """

    def __init__(self, host: str) -> None:
        self.found: list[str] = []
        self._done = threading.Event()
        threading.Thread(target=self._ask, args=(host,), daemon=True, name="web-lookup").start()

    def _ask(self, host: str) -> None:
        try:
            self.found = [str(info[4][0]) for info in socket.getaddrinfo(host, None)]
        except (OSError, UnicodeError) as exc:
            logger.info("web: could not resolve %r: %s", host, exc)
        finally:
            self._done.set()

    def wait(self) -> list[str]:
        """What has been found, after `_PATIENCE` at the latest and at once after Stop."""
        until = time.monotonic() + _PATIENCE
        while not self._done.wait(0.05):
            if hang_up.stopped() or time.monotonic() > until:
                break
        return self.found


class _Unfound(WebError):
    """Nobody knows where the site is, because there is none or because we are `offline`."""

    def __init__(self, host: str, offline: bool) -> None:
        self.offline = offline
        if offline:
            super().__init__(f"can't reach {host}. Is this computer online?", _SAY_SO)
        else:
            super().__init__(f"there is no site called {host}.", "web_search finds the right one.")


def _find(host: str) -> list[str]:
    """The addresses of `host`. "No such site, or this computer is offline" left it to the person
    to find out which, so another one is looked up as well when this one can't be found."""
    lookup = _Lookup(host)
    found, online = lookup.wait(), True
    if not found and not hang_up.stopped():
        online = bool(_Lookup("www.bing.com").wait())
        found = lookup.wait() if online else lookup.found
    if found:
        return found
    if hang_up.stopped():
        raise WebError(f"looking for {host} was stopped.")
    raise _Unfound(host, offline=not online)


def _ip_is_blocked(ip: str) -> bool:
    """True if `ip` is loopback/link-local/private/reserved/multicast.

    Reusable SSRF guard: refuses 127/8, 10/8, 172.16/12, 192.168/16,
    169.254/16, ::1, fc00::/7, etc. so a URL (or a redirect hop) can't be
    used to reach internal services.
    """
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        # Not a literal IP — treat as unsafe; we only ever pass resolved IPs.
        return True
    # ipaddress flags cover loopback, link-local, private, reserved,
    # multicast and the unspecified address (0.0.0.0 / ::).
    return (
        addr.is_loopback
        or addr.is_link_local
        or addr.is_private
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


def _check(url: str) -> None:
    """Refuse what isn't a page on the public web. We refuse if *any* resolved address is unsafe
    (DNS rebinding / multi-record defence)."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        raise WebError(f"{url} is not a web address.") from None
    if parts.scheme.lower() not in ("http", "https"):
        raise WebError(f"web_fetch opens web pages only, not {url}.")
    if not host:
        raise WebError(f"{url} is not a web address.")
    if blocked := next((ip for ip in _find(host) if _ip_is_blocked(ip)), ""):
        # A name that leads home is a surprise: a hotel's sign-in page, or a filter for adverts.
        which = host if host == blocked else f"{host} is {blocked}"
        raise WebError(
            f"web_fetch doesn't open addresses on this computer or in the home network ({which}).",
            "For those, use run_bash with curl and network=true, which asks the person first.",
        )


_LINK_RX = re.compile(r"\[[^\]]*\]\(\s*<?([^\s>)]+)[^)]*\)")
_LOCAL_RX = re.compile(r"file:|[a-z]:[\\/]|[\\/~](?!/)", re.IGNORECASE)


def _file_path(url: str) -> str:
    if url[:5].lower() != "file:":
        return url
    parts = urlsplit(url)
    # "file://C:/notes.txt" is one slash short, and often written.
    drive = f"/{parts.netloc}" if parts.netloc.endswith(":") else ""
    return url2pathname(drive + parts.path)


def address(typed: str) -> str:
    """The address that is meant by what a model or a person wrote: "example.com" and
    "<https://example.com>" were refused, and a small model then gave up on the page."""
    url = str(typed).strip()
    if link := _LINK_RX.fullmatch(url):
        url = link.group(1)
    url = url.strip("<>\"'` \t\r\n")
    if _LOCAL_RX.match(url):
        raise WebError(
            f"{url} is a file on this computer.", f"read_file opens it: path={_file_path(url)}"
        )
    if url.startswith("//"):
        url = "https:" + url
    if not re.match(r"[a-z][a-z0-9+.-]*://", url, re.IGNORECASE):
        if re.match(r"(?:mailto|tel|data|javascript|about|blob):", url, re.IGNORECASE):
            raise WebError(f"web_fetch opens web pages only, not {url[:80]}.")
        url = "https://" + url
    host = (urlsplit(url).hostname or "") if "[" not in url else "ip"
    if not host or re.search(r"\s", url) or ("." not in host and host not in ("ip", "localhost")):
        raise WebError(f'"{typed}" is not a web address.', "web_search finds one.")
    return url


# --------------------------------------------------------------- asking ----


def new_call(verify: bool = True) -> hang_up.Call:
    """A call whose requests go by the certificates this computer trusts, like its browsers do."""
    call = hang_up.Call()
    if verify:
        call.adapter = hang_up.Trusting(call)
    else:  # chosen by the person, who doesn't need to read it again under every request
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    return call


@contextlib.contextmanager
def _within(seconds: float, verify: bool) -> Iterator[tuple[requests.Session, hang_up.Call]]:
    """A session whose requests end after `seconds`, or with the reply they are made for.

    `requests` counts from one piece of data to the next, so a server that sends a letter now and
    then kept a reply waiting for as long as it liked.
    """
    reply, call, done = hang_up.current(), new_call(verify), threading.Event()

    def watch() -> None:
        until = time.monotonic() + seconds
        while not done.wait(0.1):
            if time.monotonic() > until or (reply is not None and reply.ended):
                call.hang_up()
                return

    threading.Thread(target=watch, daemon=True, name="web-limit").start()
    try:
        with requests.Session() as session, hang_up.on(call):
            hang_up.listen(session)
            yield session, call
    finally:
        done.set()


def describe_request_error(exc: Exception, url: str) -> str:
    """One actionable line for a failed HTTP request.

    The raw `requests` exception string is a nested wall of urllib3 detail —
    useless to the user and, worse, useless to the *model*, which then retries
    the same doomed call. Name the actual cause and the actual fix.
    """
    text = str(exc)
    host = ""
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        host = ""

    if isinstance(exc, requests.exceptions.SSLError) and speaks_no_https(exc):
        return (
            f"ERROR: {host or url} takes no secure connection there. If the page is meant to be "
            "open to everyone on this network, its address begins with http:// and not https://."
        )
    if isinstance(exc, requests.exceptions.SSLError):
        # Overwhelmingly a corporate/school TLS-inspecting proxy, not a real
        # attack — and there is a supported switch for it, so say so.
        return (
            f"ERROR: the certificate of {host or url} was not accepted, so nothing was opened. "
            "This usually means that an antivirus program or the network of an office or a school "
            "is intercepting HTTPS with a certificate of its own. Do NOT retry this URL as-is: "
            "the person can install that certificate on this computer, or run "
            "`/set insecure_ssl true`, which switches the check off and makes every connection "
            "less safe."
        )
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return f"ERROR: {host or url} doesn't answer. It may be down, or this network blocks it."
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return f"ERROR: {host or url} took too long to answer. It may be busy: try again later."
    if isinstance(exc, requests.exceptions.TooManyRedirects):
        return f"ERROR: too many redirects from {host or url}."
    if isinstance(exc, requests.exceptions.ProxyError):
        return (
            f"ERROR: the proxy this computer goes online through didn't let us reach {host or url}."
        )
    if isinstance(exc, requests.exceptions.ConnectionError):
        lowered = text.lower()
        if any(
            sign in lowered
            for sign in ("name or service not known", "nodename nor servname", "nameresolution")
        ):
            return f"ERROR: can't reach {host or url}. Is this computer online?"
        if "connection refused" in lowered or _was_refused(exc):
            return f"ERROR: {host or url} refused the connection."
        return f"ERROR: can't reach {host or url}. It may be down, or this computer is offline."
    # Anything else: one line of the underlying message, never the traceback.
    first = text.splitlines()[0] if text else exc.__class__.__name__
    return f"ERROR: fetch failed for {host or url}: {_one_line(first)}"


def speaks_no_https(exc: Exception) -> bool:
    """Did the other side answer in plain http? No certificate is the matter then.

    "An antivirus program is intercepting HTTPS" was said for a router's own page.
    """
    text = str(exc).lower().replace("_", " ")
    return any(
        sign in text for sign in ("wrong version number", "unknown protocol", "http request")
    )


def _was_refused(exc: BaseException | None) -> bool:
    """By what lies under it: Windows puts it in words of its own, in the person's language."""
    while exc is not None and not isinstance(exc, ConnectionRefusedError):
        exc = exc.__cause__ or exc.__context__
    return exc is not None


def _one_line(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# -------------------------------------------------------------- one page ----

_SECONDS = 60.0
_HOPS = 10
_MOST_OF_A_PAGE = 5_000_000
_MOST_OF_A_FILE = 30_000_000
_HEADERS = {
    "User-Agent": f"Mozilla/5.0 (compatible; Cagentic/{__version__})",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.8,*;q=0.5",
}

# What a server calls the files `documents` can read.
_DOCUMENTS = {
    "application/pdf": ".pdf",
    "application/x-pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.oasis.opendocument.text": ".odt",
    "application/vnd.oasis.opendocument.spreadsheet": ".ods",
    "application/vnd.oasis.opendocument.presentation": ".odp",
}
_TEXT_KIND_RX = re.compile(
    r"text/|application/(?:[\w.-]+\+)?(?:json|xml|javascript|ecmascript|yaml|x-yaml|toml|sql|"
    r"x-sh|x-ndjson|graphql|x-javascript|rtf|x-httpd-php|x-subrip)\b|message/|application/.+\+json",
    re.IGNORECASE,
)
# What servers say when they don't know what a file is.
_ANY_KIND = ("", "application/octet-stream", "binary/octet-stream", "application/download")


class _Got(NamedTuple):
    url: str  # where it was in the end
    kind: str  # "page", "text", or the ending of a document
    data: bytes
    content_type: str
    status: int
    headers: Any
    note: str  # why this isn't all of it


def _download(url: str, verify: bool) -> _Got:
    with _within(_SECONDS, verify) as (session, call):
        for _ in range(_HOPS):
            _check(url)
            try:
                response = session.request(
                    "GET",
                    url,
                    headers=_HEADERS,
                    timeout=(10, 25),
                    verify=verify,
                    stream=True,
                    allow_redirects=False,
                )
            except (requests.RequestException, UnicodeError, ValueError) as exc:
                raise _failed(exc, url, call) from None
            with contextlib.closing(response):
                onward = session.get_redirect_target(response)
                if onward is None:
                    return _received(response, url, call)
            url = _onward(url, onward)
    raise WebError(f"{_host(url)} sends its readers in circles, so this page never opens.")


def _onward(url: str, to: str) -> str:
    target = urljoin(url, requote_uri(to))
    # A page moved, and what was asked for is still a place on it.
    fragment = urlsplit(url).fragment
    return f"{target}#{fragment}" if fragment and not urlsplit(target).fragment else target


def _failed(exc: Exception, url: str, call: hang_up.Call) -> WebError:
    # The traceback goes to the log file (see cagentic/logs.py); the model and the person get one
    # sentence they can act on.
    logger.warning("web: request to %r failed", url, exc_info=exc)
    if call.ended:
        return WebError(f"{_host(url)} did not finish within {_SECONDS:.0f} seconds.")
    if isinstance(exc, (requests.exceptions.InvalidURL, UnicodeError)):
        return WebError(f"{url} is not a web address.")
    return WebError(describe_request_error(exc, url).removeprefix("ERROR: "))


def _received(response: requests.Response, url: str, call: hang_up.Call) -> _Got:
    declared = response.headers.get("Content-Type", "")
    name = declared.split(";")[0].strip().lower()
    size = _length(response)
    ending = _DOCUMENTS.get(name) or (_ending(response, url) if name in _ANY_KIND else "")
    ok = response.status_code < 400
    if ok and not (ending or name in _ANY_KIND or _TEXT_KIND_RX.match(name)):
        raise _not_text(name, size, url)
    most = _MOST_OF_A_FILE if ending in documents.SUPPORTED else _MOST_OF_A_PAGE
    if ok and ending in documents.SUPPORTED and size > most:
        raise WebError(f"this file is {fmt_bytes(size)}, more than web_fetch reads ({url}).")

    if response.headers.get("Content-Encoding", "").strip().lower() in _cannot_unpack():
        raise WebError(f"{_host(url)} sent this page packed in a way that can't be opened here.")
    data, note = bytearray(), ""
    # A connection that ends early is noticed below. urllib3 raises an error for it instead and
    # drops the piece it was reading, which is why the pieces are small as well.
    response.raw.enforce_content_length = False
    try:
        for chunk in response.iter_content(2048):
            data += chunk
            if len(data) >= most:
                del data[most:]
                note = f"This is the beginning: the page is larger than {fmt_bytes(most)}."
                break
        else:
            if call.ended:  # on a Mac our own end of the connection reads like the page's
                note = _TOO_SLOW
            elif size > len(data) and "Content-Encoding" not in response.headers:
                note = _BROKEN_OFF
    except requests.RequestException as exc:
        # What has come is worth more than an error: articles stand at the beginning of a page,
        # and advertisements at the end.
        if not data:
            raise _failed(exc, url, call) from None
        note = _TOO_SLOW if call.ended else _BROKEN_OFF

    kind = ending
    if data[:5] == b"%PDF-":
        kind = ".pdf"
    elif not ending:
        kind = _sniffed(bytes(data[:2048]), name)
    if not kind:
        raise _not_text(name, size or len(data), url)
    return _Got(url, kind, bytes(data), declared, response.status_code, response.headers, note)


_BROKEN_OFF = "This is the beginning: the connection broke off before the rest came."
_TOO_SLOW = f"This is the beginning: the rest had not come after {_SECONDS:.0f} seconds."


def _length(response: requests.Response) -> int:
    said = response.headers.get("Content-Length", "")
    return int(said) if said.isdecimal() else 0


def _ending(response: requests.Response, url: str) -> str:
    """The ending of the file's name, if it is one of a document."""
    named = re.search(
        r"filename\*?=(?:UTF-8'')?\"?([^\";]+)",
        response.headers.get("Content-Disposition", ""),
        re.IGNORECASE,
    )
    name = unquote(named.group(1)) if named else unquote(urlsplit(url).path)
    ending = PurePosixPath(name.strip()).suffix.lower()
    return ending if ending in documents.SUPPORTED else ""


def _sniffed(start: bytes, name: str) -> str:
    """What a server's answer is when it isn't a document: "page", "text", or "" for neither."""
    if b"\0" in start and not start.startswith((b"\xff\xfe", b"\xfe\xff")):
        return ""
    if "html" in name:
        return "page"
    if name in _ANY_KIND or name in ("text/plain", "text/xml", "application/xml"):
        looks = re.match(
            rb"(?:\xef\xbb\xbf)?\s*(?:<!--.*?-->\s*)*<(?:!doctype html|html|head|body)\b",
            start,
            re.IGNORECASE | re.DOTALL,
        )
        # "text/plain" is also what the source of a page is served as, to be read as such.
        return "page" if looks and name != "text/plain" else "text"
    return "text"


@lru_cache(maxsize=1)
def _cannot_unpack() -> frozenset[str]:
    from urllib3.util.request import ACCEPT_ENCODING

    return frozenset({"br", "zstd", "compress", "x-compress"} - set(ACCEPT_ENCODING.split(",")))


def _not_text(name: str, size: int, url: str) -> WebError:
    what = {
        "image": "a picture",
        "video": "a video",
        "audio": "a sound file",
        "font": "a font",
    }.get(name.split("/")[0], "a file that can't be read as text")
    # Which name a server gives a file says little to anyone: "application/octet-stream".
    about = f"{name}, {fmt_bytes(size)}" if size else name
    return WebError(
        f"this address is {what} ({about or 'no text'}), and web_fetch reads text only.",
        f"To save it on the computer, use run_bash with network=true: curl -L -O {url}",
    )


def _host(url: str) -> str:
    try:
        return urlsplit(url).hostname or url
    except ValueError:
        return url


# --------------------------------------------------------- what it says ----


class _Read(NamedTuple):
    head: str
    text: str
    notes: tuple[str, ...]
    at: float


# A long page is read in parts, and downloading it anew for each of them is slow and may give
# another page. The first part always is a new look: "has the price changed?"
_LATELY: OrderedDict[tuple[str, str], _Read] = OrderedDict()
_LATELY_LOCK = threading.Lock()
_KEEP = 8
_KEEP_SECONDS = 900.0


_LEFT_OUT = 'Menus, comments and link addresses are left out; view="everything" has them.'


def fetch(
    url: str,
    *,
    view: str = "article",
    part: int = 1,
    room: int = 15_000,
    verify: bool = True,
    browser: bool = False,
) -> str:
    """The page at `url` as text, about `room` characters of it at a time.

    `view` is "article", "everything" (with the menus and the addresses of all links) or "source".
    `browser` says whether the browser tools could show a page that this can't.
    """
    view = view if view in ("everything", "source") else "article"
    try:
        asked = address(url)
        read = _lately(asked, view) if part > 1 else None
        if read is None:
            read = _open(asked, view, verify, browser, plain=asked != str(url).strip())
            _remember(asked, view, read)
        return _shown(read, part, room)
    except WebError as exc:
        return f"ERROR: {exc}"


def in_the_browser(page: dict, *, view: str, part: int, room: int) -> str:
    """The same for a page that is open in the person's browser, as extension/page.js took it."""
    return _shown(_open_there(page, view == "everything"), part, room)


def as_file(page: dict) -> tuple[str, str]:
    """That page as a file to go with a message: its name, and what is in it. When something is
    selected on the page, that is what is meant."""
    selected = str(page.get("selection") or "").strip()
    title, url = _one_line(str(page.get("title") or ""), 80), str(page.get("url") or "")
    if selected:
        text = (
            f"{title or _host(url)}\n{url}\n\n[The part of the page that is selected]\n{selected}"
        )
    else:
        read = _open_there(page, everything=False)
        text = f"{read.head}\n\n{read.text}"
    # What stands before a slash would be taken for a folder: "AC/DC" came as "DC".
    return re.sub(r"[\\/]+", "-", title or _host(url) or "Page") + ".md", text + "\n"


def _open_there(page: dict, everything: bool) -> _Read:
    url = str(page.get("url") or "")
    read = web_text.read(str(page.get("html") or ""), url, everything=everything)
    text = read.text
    for frame in page.get("frames") or ():
        where = str(frame.get("url") or "")
        inside = web_text.read(str(frame.get("html") or ""), where, everything=everything).text
        if inside:
            text = f"{text}\n\n[In a frame of the page, {where}]\n{inside}".strip()
    if not text:
        raise WebError(f"there is no text on this page ({url}). It may still be loading.")
    head = f"{_one_line(read.title) or _host(url)}\n{url}"
    if read.published:
        head += f"\nPublished {read.published}"
    return _Read(head, text, () if read.whole else (_LEFT_OUT,), time.monotonic())


def _open(url: str, view: str, verify: bool, browser: bool, plain: bool) -> _Read:
    try:
        got = _download(url, verify)
        page = _page(got, view)
        # "Redirecting…": a page that only sends its readers on.
        for _ in range(3):
            if not (page and page.leads_to and len(page.text) < 400):
                break
            got = _download(page.leads_to, verify)
            page = _page(got, view)
    except WebError as exc:
        # Whoever left out "https://" may have meant a site that never had it.
        again = plain and url.startswith("https://") and "://" not in url[8:]
        if again and not isinstance(exc, _Unfound) and not hang_up.stopped():
            with contextlib.suppress(WebError):
                return _open("http://" + url[8:], view, verify, browser, plain=False)
        raise
    if got.status >= 400 or _wants_a_person(got, page):
        raise _refused(got, page, browser)
    if page is None:
        return _of_file(got)
    if page.empty == "script" and len(page.text) < 100:
        about = f"It says about itself: {_one_line(page.about, 300)}\n" if page.about else ""
        raise WebError(
            f"{_one_line(page.title) or _host(got.url)} only shows its text in a browser "
            "(it needs JavaScript).",
            about + _elsewhere(browser),
        )
    if not page.text:
        raise WebError(f"there is no text on this page ({got.url}).", _elsewhere(browser))
    notes = [got.note] if got.note else []
    if page.empty == "script":
        notes.append(f"The page needs JavaScript to show the rest. {_elsewhere(browser)}")
    if not page.whole:
        notes.append(_LEFT_OUT)
    title = _one_line(page.title) or _host(got.url)
    head = f"{title}\n{got.url}" + (f"\nPublished {page.published}" if page.published else "")
    return _Read(head, page.text, tuple(notes), time.monotonic())


def _page(got: _Got, view: str) -> web_text.Page | None:
    """What a web page says, or None when it is another kind of file."""
    if got.kind != "page":
        return None
    source = web_text.decode(got.data, got.content_type)
    if view == "source":
        return web_text.Page(_one_line(web_text.parse(source).title), source.strip())
    return web_text.read(source, got.url, everything=view == "everything")


def _of_file(got: _Got) -> _Read:
    notes = (got.note,) if got.note else ()
    name = PurePosixPath(unquote(urlsplit(got.url).path)).name or _host(got.url)
    if got.kind == "text":
        text = web_text.decode(got.data, got.content_type).strip()
        if not text:
            raise WebError(f"this file is empty ({got.url}).")
    else:
        if got.note:
            raise WebError(
                f"only the beginning of this file came, so it can't be opened ({got.url})."
            )
        text = _document(got)
    head = f"{_one_line(name)} ({fmt_bytes(len(got.data))})\n{got.url}"
    return _Read(head, text, notes, time.monotonic())


def _document(got: _Got) -> str:
    with tempfile.TemporaryDirectory(prefix="cagentic-", ignore_cleanup_errors=True) as folder:
        path = Path(folder, "file" + got.kind)
        path.write_bytes(got.data)
        try:
            text = documents.extract_text(path, most=None)
        except documents.DocumentError as exc:
            raise WebError(f"{exc} ({got.url})") from None
    if text in (documents._SCANNED, documents._NO_TEXT):
        raise WebError(f"this file is pictures of pages, with no text to read ({got.url}).")
    return text


def _shown(read: _Read, part: int, room: int) -> str:
    parts = _parts(read.text, room)
    if part > len(parts):
        only = "only one part" if len(parts) == 1 else f"only {len(parts)} parts"
        raise WebError(f"this page has {only}, so there is no part {part}.")
    part = max(1, part)
    notes = list(read.notes) if part == 1 else []
    if len(parts) > 1:
        more = f"; part={part + 1} reads on" if part < len(parts) else ", the end"
        notes.insert(0, f"Part {part} of {len(parts)}{more}.")
    text = f"{read.head}\n\n{parts[part - 1]}"
    return f"{text}\n\n[{' '.join(notes)}]" if notes else text


def _parts(text: str, room: int) -> list[str]:
    """`text` in pieces of at most about `room` characters, broken where it takes a breath."""
    found = []
    # A last part of three lines is not worth another step.
    while len(text) > room * 1.1:
        cut = room
        for mark, least in (("\n#", 0.7), ("\n\n", 0.5), ("\n", 0.5), (". ", 0.5), (" ", 0.5)):
            at = text.rfind(mark, int(room * least), room)
            if at > 0:
                cut = at + (mark == ". ")
                break
        found.append(text[:cut].rstrip())
        text = text[cut:].lstrip("\n ") if cut < room else text[cut:]
    return [*found, text]


def _lately(url: str, view: str) -> _Read | None:
    with _LATELY_LOCK:
        read = _LATELY.get((url, view))
    return read if read and time.monotonic() - read.at < _KEEP_SECONDS else None


def _remember(url: str, view: str, read: _Read) -> None:
    with _LATELY_LOCK:
        _LATELY[url, view] = read
        _LATELY.move_to_end((url, view))
        while len(_LATELY) > _KEEP:
            _LATELY.popitem(last=False)


# --------------------------------------------------------- refusals ----

# The titles of the pages that stand between a program and the real one.
_FOR_PEOPLE_RX = re.compile(
    r"just a moment|attention required|access (?:to this page has been )?denied|"
    r"pardon our interruption|are you (?:a )?(?:human|robot)|robot check|security check|"
    r"verif(?:y|ying)[\w ]{0,30} human|human verification|bot verification|checking your browser|"
    r"client challenge|captcha|ddos-guard|unusual traffic",
    re.IGNORECASE,
)


def _wants_a_person(got: _Got, page: web_text.Page | None) -> bool:
    """Whether this is a check for bots in place of the page. They often come with a 200."""
    if got.headers.get("cf-mitigated", "").lower() == "challenge":
        return True
    return (
        page is not None
        and len(page.text) < 1500
        and bool(_FOR_PEOPLE_RX.match(page.title.strip()))
    )


def _elsewhere(browser: bool) -> str:
    if browser:
        return "browser_open can show it in the person's own browser."
    return "Look for the same thing on another page with web_search."


def _refused(got: _Got, page: web_text.Page | None, browser: bool) -> WebError:
    host, status = _host(got.url), got.status
    if _wants_a_person(got, page) or status == 403:
        code = f" ({status})" if status >= 400 else ""
        return WebError(f"{host} doesn't let programs read this page{code}.", _elsewhere(browser))
    if status in (401, 407):
        return WebError(
            f"{host} shows this page only to people who are signed in ({status}).",
            "browser_open can show it if the person is." if browser else _elsewhere(browser),
        )
    instead = "Try later, or another page."
    if status in (404, 410):
        said = f"{host} has no page at this address ({status})."
        instead = "web_search finds the right one."
    elif status == 429:
        said = f"{host} gets too many requests at the moment (429)."
    elif status >= 500:
        said = f"{host} has a problem of its own at the moment ({status})."
    else:
        said, instead = f"{host} refused the request ({status}).", ""
    if page is None and got.kind == "text":  # an interface that says what it didn't like
        answer = _one_line(web_text.decode(got.data, got.content_type), 500)
        instead = f"It says: {answer}\n{instead}".strip() if answer else instead
    return WebError(said, instead)


# ---------------------------------------------------------------- search ----

# DuckDuckGo answers a *GET* on duckduckgo.com/html/ with HTTP 202 and an
# anti-bot "anomaly" interstitial carrying zero results, so every search failed
# with a bare `ERROR: HTTP 202`. The form on that page POSTs to
# html.duckduckgo.com, and that endpoint answers 200 with real results.
_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"
_BING_RSS_ENDPOINT = "https://www.bing.com/search"
_SEARCH_SECONDS = 20.0
# DuckDuckGo turns longer ones away, and no search gets better by being a paragraph.
_LONGEST_QUERY = 400

# Search pages increasingly challenge non-browser clients. Keep the primary
# DDG parser because its results are good, but fail over to Bing's XML/RSS
# representation when DDG serves an interstitial or is unavailable. XML is a
# much more stable fallback contract than scraping a second engine's HTML.
_SEARCH_CHALLENGE_RX = re.compile(
    r"anomaly|captcha|challenge-form|verify (?:that )?you are human|unusual traffic|"
    r"automated queries|bot check|bots use",
    re.IGNORECASE,
)
# How long DuckDuckGo is left alone after it took us for a bot: asking on keeps the block alive,
# and every search then waited for its refusal first.
_REST_SECONDS = 600.0
_ddg_rests_until = 0.0


_DDG_ROBOT = "DuckDuckGo takes this app for a robot"
_LOOKED_UP = "Nothing was looked up: tell the person so, and don't answer as if it had been."


class Hit(NamedTuple):
    title: str
    url: str
    snippet: str
    day: str = ""


class Found(NamedTuple):
    hits: list[Hit]
    source: str  # who found them
    note: str  # what there is to say about how


def search(query: str, limit: int = 10, verify: bool = True, service: Chosen | None = None) -> str:
    """Search the web with automatic fallback when a provider blocks bots."""
    asked = _tidy_query(query)
    if not asked:
        return "ERROR: query must not be empty"
    limit = max(1, min(limit, 20))
    try:
        hits, source, note = find(asked, limit, verify, service)
    except WebError as exc:
        return f"ERROR: {exc}"
    if not hits:
        return f"(no results for {asked}; try fewer or other words)" + (note and f"\n{note}")
    rows = "\n".join(_row(hit) for hit in hits)
    head = f"{len(hits)} result{'s' if len(hits) != 1 else ''} from {source}"
    return f"{head}\n{note}\n{rows}" if note else f"{head}\n{rows}"


def find(query: str, limit: int = 10, verify: bool = True, service: Chosen | None = None) -> Found:
    """The same for a program: what was found. WebError when nobody could be asked."""
    asked = _tidy_query(query)
    unwell = ""
    if service is not None:
        hits, unwell = service.find(asked, limit, verify)
        if hang_up.stopped():
            raise WebError("the search was stopped.")
        if hits or not unwell:
            return Found(hits[:limit], service.name, "")
        # Said each time: a key that has run out looked like a search that got worse.
        unwell = f"{unwell}, so DuckDuckGo and Bing were asked instead."
    hits, source, failures = _ask_engines(asked, limit, verify)
    note = ""
    if not hits and len(failures) < 2 and (plain := _loosened(asked)) != asked:
        # A small model puts the whole question in quotes, which finds only pages with those very
        # words in that order: none.
        hits, source, more = _ask_engines(plain, limit, verify)
        note = f"Nothing was found for {asked}, so these are for {plain} without the quotes."
        failures = failures or more
    if hits or len(failures) < 2:
        return Found(hits[:limit], source, " ".join(filter(None, (unwell, note if hits else ""))))
    raise WebError(
        "the web search isn't working right now. It usually does again after a few minutes.",
        f"{unwell} {', and '.join(failures)}. {_LOOKED_UP} Do not immediately retry the same "
        "search. If you know the address of a page, web_fetch can open it.".strip(),
    )


def article(url: str, verify: bool = True) -> tuple[str, str, str]:
    """The title, the day and the whole text of a page, for a program. WebError like `fetch`."""
    read = _open(address(url), "article", verify, browser=False, plain=False)
    title, _, rest = read.head.partition("\n")
    day = re.search(r"^Published (.+)$", rest, re.MULTILINE)
    return title, day[1] if day else "", read.text


def _tidy_query(query: str) -> str:
    words = " ".join(str(query).split())
    if len(words) > _LONGEST_QUERY:
        words = words[:_LONGEST_QUERY].rsplit(" ", 1)[0]
    # "!g" sends the search to another site, which answers with a page we can't read.
    return re.sub(r"(^|\s)!+(?=\w)", r"\1", words)


def _loosened(query: str) -> str:
    return " ".join(re.sub(r"[\"“”„]", " ", query).split())


def _row(hit: Hit) -> str:
    snippet = _one_line(hit.snippet, 240)
    day = f"{hit.day}: " if hit.day and hit.day not in snippet else ""
    return f"- {hit.title}\n  {hit.url}" + (f"\n  {day}{snippet}" if snippet or day else "")


def _ask_engines(query: str, limit: int, verify: bool) -> tuple[list[Hit], str, list[str]]:
    """What the first engine that finds something found, its name, and why others didn't."""
    global _ddg_rests_until
    failures = []
    if time.monotonic() >= _ddg_rests_until:
        hits, failure = _search_ddg(query, verify)
        if hits:
            return hits, "DuckDuckGo", []
        if failure:
            failures.append(failure)
        if failure == _DDG_ROBOT:
            _ddg_rests_until = time.monotonic() + _REST_SECONDS
        if hang_up.stopped():
            raise WebError("the search was stopped.")
    else:
        failures.append(_DDG_ROBOT)
    hits, failure = _search_bing_rss(query, verify)
    if hits and _off_topic(query, hits):
        logger.warning("web_search: Bing answered %r with other things", query)
        hits, failure = [], "Bing answered with pages about something else"
    if hits:
        return hits, "Bing", []
    return [], "", [*failures, *([failure] if failure else [])]


def _off_topic(query: str, hits: list[Hit]) -> bool:
    """Whether not one result has a word of the search in it. Bing gives programs it doesn't like
    a page of anything, and a model takes that for the answer."""
    words = re.findall(r"[^\W_]{4,}", re.sub(r"\S+:\S+", " ", query.casefold()))
    # The languages written without spaces have no words to look for.
    stems = {word[:4] for word in words if max(word) < "\u0900"}
    text = " ".join(f"{h.title} {h.url} {h.snippet}" for h in hits).casefold()
    # One word may well be missing on every one of them: "best".
    return len(stems) > 1 and not any(stem in text for stem in stems)


def _clean(fragment: str) -> str:
    """Tags out, entities decoded, whitespace collapsed. Raw `&#x27;` in titles
    reached the model, which then quoted them back verbatim; and the markup's
    own newlines would break the one-line-per-field result layout."""
    return " ".join(web_text.text_of(web_text.parse(fragment).root).split())


def _unwrap(href: str) -> str:
    """DDG sometimes wraps hits as `//duckduckgo.com/l/?uddg=<encoded>`. The
    model is handed these to fetch, so give it the destination, not the
    redirector."""
    if "duckduckgo.com/l/" not in href:
        return href
    try:
        target = parse_qs(urlsplit(href).query).get("uddg", [""])[0]
    except ValueError:
        return href
    return target or href


def _reach(url: str) -> None:
    """Find an engine before asking it, see `_Lookup`. A proxy does that by itself."""
    if not requests.utils.select_proxy(url, requests.utils.get_environ_proxies(url)):
        _find(_host(url))


def _no_answer(engine: str, exc: Exception, slow: bool) -> str:
    """Why an engine said nothing, in words for a person. The log file has the details: "could not
    resolve html.duckduckgo.com — check the address or your DNS" was what an answer quoted."""
    if isinstance(exc, _Unfound) and exc.offline:
        raise WebError(
            "this computer seems to be offline, so nothing was looked up.",
            "Tell the person so, and don't answer as if it had been.",
        )
    logger.warning("web_search: the request to %s failed", engine, exc_info=exc)
    if slow or isinstance(exc, requests.exceptions.Timeout):
        return f"{engine} took too long to answer"
    return f"{engine} can't be reached"


def _search_ddg(query: str, verify: bool) -> tuple[list[Hit], str]:
    """What DuckDuckGo's page without scripts finds, or why there is nothing."""
    try:
        with _within(_SEARCH_SECONDS, verify) as (session, call):
            _reach(_DDG_ENDPOINT)
            r = session.request(
                "POST",
                _DDG_ENDPOINT,
                data={"q": query},
                headers={
                    "User-Agent": "Mozilla/5.0 cagentic/0.1",
                    # This endpoint is the search form's own target; a matching
                    # Referer makes it markedly less likely to serve the interstitial.
                    "Referer": "https://duckduckgo.com/",
                },
                timeout=15,
                verify=verify,
            )
    except (requests.RequestException, _Unfound) as exc:
        return [], _no_answer("DuckDuckGo", exc, call.ended)

    # What counts is what stands on it: a page with results is one whatever its status.
    if hits := _ddg_hits(r.text):
        return hits, ""
    if _SEARCH_CHALLENGE_RX.search(r.text):
        logger.warning("web_search: DuckDuckGo returned a bot check (HTTP %s)", r.status_code)
        return [], _DDG_ROBOT
    if r.status_code != 200:
        return [], f"DuckDuckGo turned the search away ({r.status_code})"
    if not re.search(r"\bno\s+results", r.text, re.IGNORECASE):
        logger.warning("web_search: no results and no word about it on DuckDuckGo's page")
        return [], "DuckDuckGo's page has changed and can't be read"
    return [], ""


def _ddg_hits(source: str) -> list[Hit]:
    hits: list[Hit] = []
    seen = set()
    for block in _with_class(web_text.parse(source).root, "result"):
        link = next(_with_class(block, "result__a"), None)
        href = _unwrap(link.attrs.get("href", "")) if link else ""
        # Advertisements stand among the results, and are not what anyone asked for.
        advert = "result--ad" in block.attrs["class"] or "duckduckgo.com/y.js" in href
        if link is None or advert or not href.startswith(("http://", "https://")) or href in seen:
            continue
        seen.add(href)
        title, snippet, day = " ".join(web_text.text_of(link).split()), "", ""
        if about := next(_with_class(block, "result__snippet"), None):
            snippet = " ".join(web_text.text_of(about).split())
        if dated := _DAY_RX.search(web_text.text_of(block).replace(snippet, "")):
            day = dated.group(1)
        hits.append(Hit(title or href, href, snippet, day))
    return hits


# "2026-08-01T00:00:00.0000000" beside the address of a result.
_DAY_RX = re.compile(r"(\d{4}-\d{2}-\d{2})T\d{2}:\d{2}")


def _with_class(node: web_text.Node, name: str) -> Iterator[web_text.Node]:
    """The parts below `node` that have the class `name`, but none inside another one."""
    for kid in node.kids:
        if isinstance(kid, web_text.Node):
            if name in kid.attrs.get("class", "").split():
                yield kid
            else:
                yield from _with_class(kid, name)


def _search_bing_rss(query: str, verify: bool) -> tuple[list[Hit], str]:
    """Structured fallback that avoids scraping another challenge-prone page."""
    import xml.etree.ElementTree as ET

    try:
        with _within(_SEARCH_SECONDS, verify) as (session, call):
            _reach(_BING_RSS_ENDPOINT)
            r = session.request(
                "GET",
                _BING_RSS_ENDPOINT,
                params={"q": query, "format": "rss"},
                headers={
                    "User-Agent": "Mozilla/5.0 cagentic/0.1",
                    "Accept": "application/rss+xml, application/xml, text/xml",
                },
                timeout=15,
                verify=verify,
            )
    except requests.exceptions.SSLError as exc:
        # The same will have kept DuckDuckGo away, and there is something to do about it.
        logger.warning("web_search: Bing's certificate was refused", exc_info=True)
        raise WebError(
            describe_request_error(exc, _BING_RSS_ENDPOINT).removeprefix("ERROR: "), _LOOKED_UP
        ) from None
    except (requests.RequestException, _Unfound) as exc:
        return [], _no_answer("Bing", exc, call.ended)

    if r.status_code != 200:
        return [], f"Bing turned the search away ({r.status_code})"
    try:
        root = ET.fromstring(r.content[:_MOST_OF_A_PAGE])
    except (ET.ParseError, ValueError):
        if _SEARCH_CHALLENGE_RX.search(web_text.decode(r.content[:16_384])):
            return [], "Bing takes this app for a robot"
        logger.warning("web_search: Bing returned malformed RSS")
        return [], "Bing's answer can't be read"

    hits = []
    for item in root.findall(".//item"):
        url = (item.findtext("link") or "").strip()
        if url.startswith(("http://", "https://")):
            title = _clean(item.findtext("title") or "")
            snippet = _clean(item.findtext("description") or "")
            hits.append(Hit(title or url, url, snippet, _rss_day(item.findtext("pubDate") or "")))
    return hits, ""


def _rss_day(value: str) -> str:
    from email.utils import parsedate_to_datetime

    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError):
        return ""
