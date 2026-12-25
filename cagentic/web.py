"""What the assistant gets from the web: one page (`fetch`).

It answers with one text for the model. A failure begins with "ERROR:" and says in a sentence what
happened and what to do instead, because the person reads it too, in the row under the reply.

- A page may send its reader on to another address, so every hop is checked again: a public one
  must not lead to this computer or the home network (`_check`).
- Every wait has an end, also with a server that sends one letter a second (`_within`).
- https is checked against what this computer trusts, not only against the list `requests` brings
  along. Antivirus programs, schools and offices read https on its way with a certificate of their
  own, which they add to Windows. Every browser takes it, and here no page and no search worked.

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
from typing import Any, NamedTuple
from urllib.parse import unquote, urljoin, urlsplit

import requests
import urllib3
from requests.utils import requote_uri

from . import __version__, documents, hang_up, web_text
from .fmt import fmt_bytes

logger = logging.getLogger(__name__)


class WebError(Exception):
    """Why there is nothing to read, in words for the model and for the person."""


# ------------------------------------------------------------- addresses ----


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
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError) as exc:
        logger.info("web: could not resolve %r: %s", host, exc)
        raise WebError(
            f"could not find {host}. Either there is no such site, or this computer is offline. "
            "web_search finds the right address."
        ) from None
    if any(_ip_is_blocked(str(info[4][0])) for info in infos):
        raise WebError(
            f"web_fetch doesn't open addresses on this computer or in the home network ({host}). "
            "For those, use run_bash with curl and network=true, which asks the person first."
        )


_LINK_RX = re.compile(r"\[[^\]]*\]\(\s*<?([^\s>)]+)[^)]*\)")
_LOCAL_RX = re.compile(r"file:|[a-z]:[\\/]|[\\/~](?!/)", re.IGNORECASE)


def address(typed: str) -> str:
    """The address that is meant by what a model or a person wrote: "example.com" and
    "<https://example.com>" were refused, and a small model then gave up on the page."""
    url = str(typed).strip()
    if link := _LINK_RX.fullmatch(url):
        url = link.group(1)
    url = url.strip("<>\"'` \t\r\n")
    if _LOCAL_RX.match(url):
        raise WebError(f"{url} is a file on this computer. read_file reads those.")
    if url.startswith("//"):
        url = "https:" + url
    if not re.match(r"[a-z][a-z0-9+.-]*://", url, re.IGNORECASE):
        if re.match(r"(?:mailto|tel|data|javascript|about|blob):", url, re.IGNORECASE):
            raise WebError(f"web_fetch opens web pages only, not {url[:80]}.")
        url = "https://" + url
    host = (urlsplit(url).hostname or "") if "[" not in url else "ip"
    if not host or re.search(r"\s", url) or ("." not in host and host not in ("ip", "localhost")):
        raise WebError(f'"{typed}" is not a web address. web_search finds one.')
    return url


# --------------------------------------------------------------- asking ----


@lru_cache(maxsize=1)
def _trusted() -> Any:
    """The certificates this computer trusts. `requests` adds its own list to them."""
    context = urllib3.util.ssl_.create_urllib3_context()
    context.load_default_certs()
    return context


class _Adapter(hang_up._Adapter):
    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, ssl_context=_trusted(), **kwargs)

    def proxy_manager_for(self, proxy: str, **kwargs: Any) -> Any:
        return super().proxy_manager_for(proxy, ssl_context=_trusted(), **kwargs)


@contextlib.contextmanager
def _within(seconds: float, verify: bool) -> Iterator[tuple[requests.Session, hang_up.Call]]:
    """A session whose requests end after `seconds`, or with the reply they are made for.

    `requests` counts from one piece of data to the next, so a server that sends a letter now and
    then kept a reply waiting for as long as it liked.
    """
    reply, call, done = hang_up.current(), hang_up.Call(), threading.Event()
    if verify:
        call.adapter = _Adapter(call)
    else:  # chosen by the person, who doesn't need to read it again under every request
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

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

    if isinstance(exc, requests.exceptions.SSLError):
        # Overwhelmingly a corporate/school TLS-inspecting proxy, not a real
        # attack — and there is a supported switch for it, so say so.
        return (
            f"ERROR: TLS certificate verification failed for {host or url}. "
            "This usually means a network appliance (corporate/school proxy, or "
            "some antivirus) is intercepting HTTPS with its own certificate. "
            "Do NOT retry this URL as-is — either install that proxy's root "
            "certificate, or the user can run `/set insecure_ssl true` to skip "
            "verification for this session (which weakens transport security)."
        )
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return f"ERROR: timed out connecting to {host or url}. The host may be down or blocked."
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return f"ERROR: {host or url} accepted the connection but sent no response in time."
    if isinstance(exc, requests.exceptions.TooManyRedirects):
        return f"ERROR: too many redirects from {host or url}."
    if isinstance(exc, requests.exceptions.ProxyError):
        return f"ERROR: the configured HTTP proxy refused the request to {host or url}."
    if isinstance(exc, requests.exceptions.ConnectionError):
        lowered = text.lower()
        if any(
            sign in lowered
            for sign in ("name or service not known", "nodename nor servname", "nameresolution")
        ):
            return f"ERROR: could not resolve {host or url} — check the address or your DNS."
        if "connection refused" in lowered:
            return f"ERROR: {host or url} refused the connection."
        return f"ERROR: could not reach {host or url} — no network route, or the host is offline."
    # Anything else: one line of the underlying message, never the traceback.
    first = text.splitlines()[0] if text else exc.__class__.__name__
    return f"ERROR: fetch failed for {host or url}: {_one_line(first)}"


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
        raise WebError(_not_text(name, size, url))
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
            if size > len(data) and "Content-Encoding" not in response.headers:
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
        raise WebError(_not_text(name, size or len(data), url))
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


def _not_text(name: str, size: int, url: str) -> str:
    what = {
        "image": "a picture",
        "video": "a video",
        "audio": "a sound file",
        "font": "a font",
    }.get(name.split("/")[0], "a file that can't be read as text")
    # Which name a server gives a file says little to anyone: "application/octet-stream".
    about = f"{name}, {fmt_bytes(size)}" if size else name
    return (
        f"this address is {what} ({about or 'no text'}), and web_fetch reads text only. To save it "
        f"on the computer, use run_bash with network=true: curl -L -O {url}"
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
    except WebError:
        # Whoever left out "https://" may have meant a site that never had it.
        if plain and url.startswith("https://") and "://" not in url[8:]:
            with contextlib.suppress(WebError):
                return _open("http://" + url[8:], view, verify, browser, plain=False)
        raise
    if got.status >= 400 or _wants_a_person(got, page):
        raise WebError(_refused(got, page, browser))
    if page is None:
        return _of_file(got)
    if page.empty == "script" and len(page.text) < 100:
        about = f" It says about itself: {_one_line(page.about, 300)}" if page.about else ""
        raise WebError(
            f"{_one_line(page.title) or _host(got.url)} only shows its text once JavaScript has "
            f"run, which web_fetch doesn't do.{about} {_elsewhere(browser)}"
        )
    if not page.text:
        raise WebError(f"there is no text on this page ({got.url}). {_elsewhere(browser)}")
    notes = [got.note] if got.note else []
    if page.empty == "script":
        notes.append(f"The page needs JavaScript to show the rest. {_elsewhere(browser)}")
    if not page.whole:
        notes.append('Menus, comments and link addresses are left out; view="everything" has them.')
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


def _refused(got: _Got, page: web_text.Page | None, browser: bool) -> str:
    host, status = _host(got.url), got.status
    if _wants_a_person(got, page) or status == 403:
        code = f" ({status})" if status >= 400 else ""
        return f"{host} doesn't let programs read this page{code}. {_elsewhere(browser)}"
    if status in (401, 407):
        return f"{host} shows this page only to people who are signed in ({status}). " + (
            "browser_open can show it if the person is." if browser else _elsewhere(browser)
        )
    if status in (404, 410):
        said = f"{host} has no page at this address ({status}). web_search finds the right one."
    elif status == 429:
        said = f"{host} gets too many requests at the moment (429). Try later, or another page."
    elif status >= 500:
        said = (
            f"{host} has a problem of its own at the moment ({status}). Try later, or another page."
        )
    else:
        said = f"{host} refused the request ({status})."
    if page is None and got.kind == "text":  # an interface that says what it didn't like
        answer = _one_line(web_text.decode(got.data, got.content_type), 500)
        said += f" It says: {answer}" if answer else ""
    return said
