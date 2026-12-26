"""The part of CalDAV (RFC 4791) one person's calendar needs: find it, read it, write to it.

What somebody knows is the address of the service, like https://caldav.icloud.com. The calendars
are three questions further on (who am I, where are my calendars, which are there), so with the
address a help page gives nothing ever arrived. `Server.home` asks them.

Nothing here is quoted in an error but the name of the host. `Refused` carries the status, and what
that means for a person is said in `integrations`.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Any, NamedTuple
from urllib.parse import quote, urljoin, urlsplit

from requests.auth import HTTPDigestAuth

_DAV, _CAL, _APPLE = "{DAV:}", "{urn:ietf:params:xml:ns:caldav}", "{http://calendarserver.org/ns/}"
_HOPS = 6

_ABOUT = """<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav" xmlns:s="http://calendarserver.org/ns/">
  <d:prop><d:resourcetype/><d:displayname/><d:current-user-principal/><d:current-user-privilege-set/>
  <c:calendar-home-set/><c:supported-calendar-component-set/><s:getctag/></d:prop>
</d:propfind>"""
_EVENTS = """<?xml version="1.0" encoding="utf-8"?>
<c:calendar-query xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
  <d:prop><d:getetag/><c:calendar-data/></d:prop>
  <c:filter><c:comp-filter name="VCALENDAR"><c:comp-filter name="VEVENT"/></c:comp-filter></c:filter>
</c:calendar-query>"""


class Refused(Exception):
    """The server answered, and it wasn't a yes."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class NoCalendar(Exception):
    """There is a server, and no calendar on it."""


class Elsewhere(Exception):
    """The address leads to another host, and the password isn't taken along."""

    def __init__(self, host: str) -> None:
        super().__init__(host)
        self.host = host


class Shelf(NamedTuple):
    """One calendar on the server."""

    url: str
    name: str
    writable: bool
    tag: str  # another one after every change in it, or "" where the server doesn't tell


class Kept(NamedTuple):
    """One event as the server keeps it."""

    url: str
    tag: str
    text: str


class _Told(NamedTuple):
    """What a server says about one address."""

    url: str
    status: str
    props: ET.Element


class Server:
    def __init__(self, session: Any, auth: Any = None, verify: bool = True) -> None:
        self.session, self.auth, self.verify = session, auth, verify

    # ------------------------------------------------------------ asking ----

    def _send(self, method: str, url: str, body: str = "", **headers: str) -> tuple[str, Any]:
        """The answer to one request, and where it came from in the end."""
        begun = url
        for _ in range(_HOPS):
            said: dict[str, Any] = {
                "auth": self.auth,
                "timeout": (10, 60),
                "verify": self.verify,
                "headers": {name.replace("_", "-"): value for name, value in headers.items()},
                # By itself `requests` turns the question into a GET on its way to the new address.
                "allow_redirects": False,
            }
            if body:
                said["data"] = body.encode("utf-8")
            if method == "PUT":
                response = self.session.put(url, **said)
            else:
                response = self.session.request(method, url, **said)
            status = response.status_code
            onward = response.headers.get("Location") if status in (301, 302, 307, 308) else None
            if onward:
                url = self._own(urljoin(url, onward), begun)
                continue
            asks = response.headers.get("WWW-Authenticate", "")
            if status == 401 and "digest" in asks.lower() and isinstance(self.auth, tuple):
                self.auth = HTTPDigestAuth(*(part.decode() for part in self.auth))
                continue
            if status >= 400:
                raise Refused(status)
            return url, response
        raise Refused(508)

    @staticmethod
    def _own(url: str, begun: str) -> str:
        """*url*, if the password may go there. iCloud keeps the calendars on a host next door."""
        to, at = urlsplit(url), urlsplit(begun)
        same = to.hostname == at.hostname or _house(to.hostname) == _house(at.hostname) != ""
        if not same or (at.scheme == "https" and to.scheme != "https"):
            raise Elsewhere(to.hostname or "?")
        return url

    def _told(self, method: str, url: str, body: str, depth: int) -> tuple[str, list[_Told]]:
        at, response = self._send(
            method, url, body, Depth=str(depth), Content_Type="application/xml; charset=utf-8"
        )
        raw = response.content
        if b"<!DOCTYPE" in raw[:1000].upper():  # a web page, or a file that unfolds into gigabytes
            raise NoCalendar
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise NoCalendar from exc
        return at, [_one(at, answer) for answer in root.iter(f"{_DAV}response")]

    # ----------------------------------------------------------- finding ----

    def home(self, url: str) -> tuple[str, bool]:
        """Where the calendars are, and whether that address is one calendar itself."""
        problem: Exception = NoCalendar()
        for begin in (url, urljoin(url, "/.well-known/caldav")):
            try:
                at, told = self._told("PROPFIND", begin, _ABOUT, 0)
                here = next(iter(told), None)
                if here is None:
                    continue
                home = _link(here, f"{_CAL}calendar-home-set")
                me = _link(here, f"{_DAV}current-user-principal")
                unsaid = here.props.find(f".//{_DAV}resourcetype") is None
                if _is_calendar(here) or (unsaid and not home and not me):
                    return (
                        at,
                        True,
                    )  # a server that doesn't say what this is: then it is as we were told
                if not home and me:
                    at, told = self._told("PROPFIND", self._own(me, url), _ABOUT, 0)
                    home = next(
                        (h for t in told if (h := _link(t, f"{_CAL}calendar-home-set"))), ""
                    )
                if home:
                    return self._own(home, url), False
                if any(_is_calendar(t) for t in self._told("PROPFIND", at, _ABOUT, 1)[1]):
                    return at, False
            except Refused as exc:
                if exc.status == 401 or exc.status >= 500:
                    raise
                problem = exc if begin == url else problem
            except NoCalendar:
                continue
        raise problem

    def shelves(self, home: str, alone: bool) -> list[Shelf]:
        """The calendars there, without the lists of tasks beside them."""
        _, told = self._told("PROPFIND", home, _ABOUT, 0 if alone else 1)
        if alone:
            told = [one._replace(url=home) for one in told[:1]]
        return [
            Shelf(
                self._own(one.url, home),
                (one.props.findtext(f".//{_DAV}displayname") or "").strip(),
                _writable(one),
                (one.props.findtext(f".//{_APPLE}getctag") or "").strip(),
            )
            for one in told
            if alone or _is_calendar(one)
        ]

    # --------------------------------------------------- reading, writing ----

    def events(self, shelf: str) -> list[Kept]:
        _, told = self._told("REPORT", shelf, _EVENTS, 1)
        kept, bare = [], []
        for one in told:
            if " 507 " in one.status:
                raise Refused(507)  # only some of them: the rest would count as called off
            text = one.props.findtext(f".//{_CAL}calendar-data") or ""
            if text.strip():
                tag = one.props.findtext(f".//{_DAV}getetag") or ""
                kept.append(Kept(one.url, tag.strip(), text))
            elif one.url and one.props.find(f".//{_DAV}getetag") is not None:
                bare.append(one.url)
        return kept + list(self._fetched(shelf, bare))

    def _fetched(self, shelf: str, urls: list[str]) -> Iterator[Kept]:
        """Events a server only named. Some want to be asked for them one list at a time."""
        for begin in range(0, len(urls), 50):
            wanted = "".join(
                f"<d:href>{_as_text(urlsplit(url).path)}</d:href>"
                for url in urls[begin : begin + 50]
            )
            body = (
                '<?xml version="1.0" encoding="utf-8"?>\n<c:calendar-multiget xmlns:d="DAV:" '
                'xmlns:c="urn:ietf:params:xml:ns:caldav"><d:prop><d:getetag/><c:calendar-data/>'
                f"</d:prop>{wanted}</c:calendar-multiget>"
            )
            for one in self._told("REPORT", shelf, body, 1)[1]:
                if text := one.props.findtext(f".//{_CAL}calendar-data"):
                    tag = one.props.findtext(f".//{_DAV}getetag") or ""
                    yield Kept(one.url, tag.strip(), text)

    def put(self, url: str, text: str, tag: str = "") -> None:
        """Write an event. With the *tag* it was read with only if nobody changed it since."""
        only_if = {"If_Match": tag} if tag and not tag.startswith("W/") else {}
        self._send("PUT", url, text, Content_Type="text/calendar; charset=utf-8", **only_if)

    def delete(self, url: str) -> None:
        try:
            self._send("DELETE", url)
        except Refused as exc:
            if exc.status not in (404, 410):  # deleted there as well
                raise


def _house(host: str | None) -> str:
    """Whose host it is: icloud.com for p42-caldav.icloud.com, "" for a bare number."""
    parts = (host or "").split(".")
    if len(parts) < 2 or parts[-1].isdigit() or ":" in parts[-1]:
        return ""
    return ".".join(parts[-3:] if len(parts[-1]) == 2 and len(parts[-2]) <= 3 else parts[-2:])


def address(shelf: str, uid: str) -> str:
    """Where a new event goes."""
    return urljoin(shelf.rstrip("/") + "/", quote(uid, safe="@") + ".ics")


def _one(at: str, answer: ET.Element) -> _Told:
    href = (answer.findtext(f"{_DAV}href") or "").strip()
    return _Told(urljoin(at, href) if href else "", answer.findtext(f"{_DAV}status") or "", answer)


def _is_calendar(one: _Told) -> bool:
    kind = one.props.find(f".//{_DAV}resourcetype")
    if kind is None or kind.find(f"{_CAL}calendar") is None:
        return False
    holds = [c.get("name", "").upper() for c in one.props.iter(f"{_CAL}comp")]
    return not holds or "VEVENT" in holds


def _writable(one: _Told) -> bool:
    rights = one.props.find(f".//{_DAV}current-user-privilege-set")
    if rights is None or len(rights) == 0:
        return True  # not said: the first event we write will tell
    named = {right.tag for privilege in rights for right in privilege}
    return any(f"{_DAV}{name}" in named for name in ("all", "write", "write-content", "bind"))


def _link(one: _Told, name: str) -> str:
    href = one.props.findtext(f".//{name}/{_DAV}href") or ""
    return urljoin(one.url, href.strip()) if href.strip() else ""


def _as_text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
