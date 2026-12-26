"""What is unread in a mailbox, asked over IMAP. What becomes of it is `inbox`'s business.

Every provider but Microsoft's lets a program in this way, with a user name and a password. Only the
heads of the mails are fetched, and nothing over there is changed.

It stands on the standard library's `imaplib`, which has to be told what a mail program knows:

- Which certificates count. Left alone it takes any, so the password went to whoever answered in the
  server's place: on a hotel's or a café's network that can be anybody.
- That a name or a password can hold a "ş". It knows ASCII only, and named the letter it couldn't send
  in its error, which was a letter of the password.
- That the name of a folder can have a space in it, until the Pythons of late 2026.
"""

from __future__ import annotations

import base64
import contextlib
import imaplib
import ipaddress
import re
import ssl
import time
from collections.abc import Callable, Iterator
from datetime import timezone
from email import policy
from email.message import Message
from email.parser import Parser
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Any, NamedTuple

from requests.utils import DEFAULT_CA_BUNDLE_PATH

from . import hang_up

_ANSWER = 15.0  # seconds for one answer
_KNOCK = 6.0  # for a server whose name is only a guess
# Where a connection begins in the open and is secured before the sign-in, and what the attempt to
# secure it from the start comes to at another port like that.
_SECURE_LATER = (143, 1143)
_TALKS_FIRST = (
    "WRONG_VERSION_NUMBER",
    "UNKNOWN_PROTOCOL",
    "PACKET_LENGTH_TOO_LONG",
    "RECORD_LAYER_FAILURE",
)


class Provider(NamedTuple):
    who: str
    domains: str  # what stands behind the @ of its addresses
    hosts: str  # its servers
    server: str
    wants: str = ""  # behind its name: what it asks for that a person can't know


def _own_password(where: str, called: str = "an app password") -> str:
    return f"wants {called} here, not your usual one. {where}"


_SWITCHED_OFF = (
    "lets mail programs in only after you switch that on: on its website, in the settings of your "
    "mailbox, under POP3 and IMAP."
)
_NEVER = (
    "lets no other program read mail with a password any more, so mail from Outlook.com, Hotmail and "
    "Microsoft 365 can't be connected."
)
PROVIDERS = (
    Provider(
        "Google",
        r"(?:gmail|googlemail)\.com",
        r"(?:.+\.)?(?:gmail|googlemail|google)\.com",
        "imap.gmail.com",
        _own_password(
            "Make one at myaccount.google.com/apppasswords. Two-step verification has to be on for "
            "that."
        ),
    ),
    Provider(
        "Apple",
        r"(?:icloud|me|mac)\.com",
        r"(?:.+\.)?(?:icloud|me|mac)\.com",
        "imap.mail.me.com",
        _own_password(
            "Make one at account.apple.com, under Sign-In and Security.", "an app-specific password"
        ),
    ),
    Provider(
        "Microsoft",
        r"(?:outlook|hotmail|live|msn|windowslive)\.[a-z.]+",
        r"(?:.+\.)?(?:outlook|office365|office|hotmail|live)\.com",
        "outlook.office365.com",
        _NEVER,
    ),
    Provider(
        "Yahoo",
        r"yahoo\.[a-z.]+|(?:ymail|rocketmail)\.com",
        r"(?:.+\.)?yahoo\.[a-z.]+",
        "imap.mail.yahoo.com",
        _own_password("Make one on its website, on the page about your account's security."),
    ),
    Provider(
        "AOL",
        r"aol\.[a-z.]+",
        r"(?:.+\.)?aol\.com",
        "imap.aol.com",
        _own_password("Make one on its website, on the page about your account's security."),
    ),
    Provider("GMX", r"gmx\.(?!com$)[a-z.]+", r"(?:.+\.)?gmx\.net", "imap.gmx.net", _SWITCHED_OFF),
    Provider("GMX", r"gmx\.com", r"(?:.+\.)?gmx\.com", "imap.gmx.com", _SWITCHED_OFF),
    Provider("WEB.DE", r"web\.de", r"(?:.+\.)?web\.de", "imap.web.de", _SWITCHED_OFF),
    Provider(
        "T-Online",
        r"(?:t-online|magenta)\.de",
        r"(?:.+\.)?t-online\.de",
        "secureimap.t-online.de",
        "wants its separate password for mail programs here, not the one of your Telekom login. You "
        "set it in the settings of your e-mail there.",
    ),
    Provider(
        "Fastmail",
        r"fastmail\.[a-z.]+",
        r"(?:.+\.)?fastmail\.com",
        "imap.fastmail.com",
        _own_password("Make one in its settings, under Privacy & Security."),
    ),
    Provider("Freenet", r"freenet\.de", r"(?:.+\.)?freenet\.de", "mx.freenet.de"),
    Provider(
        "Proton Mail",
        r"(?:proton|protonmail)\.[a-z.]+|pm\.me",
        r"(?:.+\.)?proton(?:mail)?\.[a-z.]+",
        "127.0.0.1:1143",
        "can only be read through its own program, Proton Mail Bridge, with the password that program "
        "shows.",
    ),
)


def closed(provider: Provider | None) -> bool:
    """Whether a mailbox there can't be read whatever is typed."""
    return provider is not None and provider.wants == _NEVER


class Server(NamedTuple):
    host: str
    port: int
    sure: bool = True  # not a guess

    @property
    def here(self) -> bool:
        """On this computer, as Proton's Bridge is: what it sends goes over no network."""
        if self.host == "localhost":
            return True
        with contextlib.suppress(ValueError):
            return ipaddress.ip_address(self.host).is_loopback
        return False


class Mail(NamedTuple):
    uid: str  # its number in the folder
    name: str  # its own, the same in every folder
    subject: str
    sender: str
    came: float


class Found(NamedTuple):
    unread: list[str]  # the numbers of all unread mails
    counted: str  # what those numbers belong to: they begin anew when this changes
    newest: list[Mail]
    server: Server
    user: str


class Refused(Exception):
    """The server didn't accept the user name or the password. *said* are its own words, if they
    say more than that."""

    def __init__(self, server: Server, said: str = "") -> None:
        super().__init__(said)
        self.server = server
        self.said = said


class NoFolder(Exception):
    def __init__(self, name: str, there: list[str]) -> None:
        super().__init__(name)
        self.name = name
        self.there = there


class NoServer(Exception):
    """No mail server was found for an address."""


def domain_of(address: str) -> str:
    return address.rpartition("@")[2].strip().rstrip(".").lower() if "@" in address else ""


def provider_of(address: str, host: str = "") -> Provider | None:
    """Whose mailbox it is, by its server where that is known: many companies have theirs at Google."""
    if host:
        return next((p for p in PROVIDERS if re.fullmatch(p.hosts, host.lower())), None)
    domain = domain_of(address)
    return next((p for p in PROVIDERS if re.fullmatch(p.domains, domain)), None)


def _parted(typed: str) -> tuple[str, int]:
    """A server as it was typed: with a port, with imaps://, or as the address of a website."""
    text = re.sub(r"^[a-z0-9+.-]+://", "", typed.strip().lower()).split("/")[0].strip().rstrip(".")
    host, colon, port = text.rpartition(":")
    if colon and port.isdigit() and ":" not in host.strip("[]"):
        return host.strip("[]"), int(port)
    return text.strip("[]"), 0


def servers(address: str, host: str = "", port: int = 0) -> list[Server]:
    """Where the mailbox may be: the server that was named, the provider's, or the usual names."""
    host, its_port = _parted(host)
    provider = provider_of(address, host)
    if provider and (not host or not host.startswith(("imap", "mx.", "secureimap", "outlook."))):
        host, its_port = _parted(provider.server)  # "gmail.com" was named, or nothing
    port = its_port or port or 993
    if host:
        return [Server(host, port)]
    domain = domain_of(address)
    return [Server(name, port, sure=False) for name in (f"imap.{domain}", f"mail.{domain}", domain)]


# --------------------------------------------------------------- the asking ----


@lru_cache(maxsize=2)
def _trusted(check: bool) -> ssl.SSLContext:
    """The certificates this computer trusts, and the list that `requests` brings along: a Mac's
    Python has none of its own."""
    context = ssl.create_default_context()
    with contextlib.suppress(OSError):
        context.load_verify_locations(DEFAULT_CA_BUNDLE_PATH)
    if not check:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def _connected(server: Server, check: bool) -> imaplib.IMAP4:
    # A program on this computer signs for itself, and there is nobody in between.
    context = _trusted(check and not server.here)
    wait = _ANSWER if server.sure else _KNOCK
    if server.port not in _SECURE_LATER:
        try:
            return imaplib.IMAP4_SSL(server.host, server.port, ssl_context=context, timeout=wait)
        except ssl.SSLCertVerificationError:
            raise
        except ssl.SSLError as exc:
            # By its words: Python before 3.13 has no `reason` for what newer OpenSSLs say here.
            said = str(exc).upper().replace(" ", "_")
            if not any(reason in said for reason in _TALKS_FIRST):
                raise
    client = imaplib.IMAP4(server.host, server.port, timeout=wait)
    if "STARTTLS" in client.capabilities:
        client.starttls(ssl_context=context)
    elif not server.here:
        client.shutdown()
        raise ssl.SSLError("not offered")  # never a password in the open
    return client


def _open(candidates: list[Server], check: bool) -> tuple[imaplib.IMAP4, Server]:
    failed: Exception | None = None
    for server in candidates:
        if hang_up.stopped():
            break
        try:
            client = _connected(server, check)
            if (call := hang_up.current()) is not None:
                call.connected(
                    client.sock
                )  # cut at once after a Stop, before the password goes out
            return client, server
        except (OSError, imaplib.IMAP4.error) as exc:
            if server.sure:
                raise
            # A name that isn't there says less than a server that didn't want to.
            if failed is None or not isinstance(exc, OSError) or isinstance(exc, ssl.SSLError):
                failed = exc
    raise NoServer from failed


def _word(text: str) -> str:
    """A name the way IMAP wants it. The library puts it in quotes itself only since late 2026."""
    if re.fullmatch(r"[A-Za-z0-9_.@+=&/-]+", text):
        return text
    return '"' + re.sub(r'(["\\])', r"\\\1", text) + '"'


def _said(exc: Exception) -> str:
    """The server's words in an error of the library, which holds them as text or as bytes."""
    said = exc.args[0] if exc.args else ""
    said = said.decode("utf-8", "replace") if isinstance(said, bytes) else str(said)
    if found := re.search(r"command error: \w+ \[b?['\"](.*)['\"]\]$", said):
        said = found[1]
    return " ".join(re.sub(r"\[[^\]]*\]|\(Failure\)", " ", said).split())[:200]


def _signed_in(client: Any, server: Server, address: str, password: str) -> str:
    names = [address]
    if server.host.endswith(".me.com") and "@" in address:
        names.insert(0, address.partition("@")[0])  # what Apple says to try first
    refused: Exception | None = None
    for name in names:
        try:
            if (name + password).isascii():
                client.login(_word(name), password)
            else:
                sent = f"\0{name}\0{password}".encode()
                client.authenticate("PLAIN", lambda _, sent=sent: sent)
            return name
        except imaplib.IMAP4.abort:
            raise
        except imaplib.IMAP4.error as exc:
            refused = exc
    said = _said(refused) if refused else ""
    if any(own and own in said for own in (password, address)):
        said = ""
    usual = r"(?i).*\b(credentials|authenticat|authenticate|authentication|login) ?(failed)?\.?$"
    raise Refused(server, "" if re.match(usual, said) else said)


def _folder(name: str) -> str:
    """A folder's name in the letters of IMAP, an UTF-7 of its own (RFC 3501, 5.1.3)."""

    def packed(found: re.Match) -> str:
        text = base64.b64encode(found[0].encode("utf-16-be")).decode().rstrip("=")
        return "&" + text.replace("/", ",") + "-"

    return re.sub(r"[^\x20-\x7e]+", packed, name.replace("&", "&-"))


def _unpacked(name: str) -> str:
    def text(found: re.Match) -> str:
        if not found[1]:
            return "&"
        packed = found[1].replace(",", "/")
        return base64.b64decode(packed + "=" * (-len(packed) % 4)).decode("utf-16-be")

    with contextlib.suppress(ValueError):
        return re.sub(r"&([^-]*)-", text, name)
    return name


def _folders(client: Any) -> list[str]:
    names = []
    _, listed = client.list()
    for line in listed or []:
        about, name = line if isinstance(line, tuple) else (line or b"", b"")
        found = re.match(rb'\([^)]*\) (?:"\\?."|NIL) (.+)$', about)
        if not found or b"\\noselect" in about.lower():
            continue
        if not name:
            name = re.sub(rb"\\(.)", rb"\1", found[1].strip(b'"'))
        names.append(_unpacked(name.decode("ascii", "replace")))
    return names


def read(
    candidates: list[Server],
    address: str,
    password: str,
    *,
    folder: str = "INBOX",
    newest: int = 50,
    check: bool = True,
    connect: Callable[[str, int], Any] | None = None,
) -> Found:
    """What is unread in a folder."""
    if connect is not None:
        server = candidates[0]
        client: Any = connect(server.host, server.port)
    else:
        client, server = _open(candidates, check)
    try:
        user = _signed_in(client, server, address, password)
        if client.select(_word(_folder(folder)), readonly=True)[0] != "OK":
            raise NoFolder(folder, _folders(client))
        _, counts = client.response("UIDVALIDITY")
        counted = str((counts or [b""])[0] or b"", "ascii")
        status, data = client.uid("search", None, "UNSEEN")
        if status != "OK":
            raise imaplib.IMAP4.error("search")
        unread = [uid.decode("ascii") for uid in (data[0] or b"").split()] if data else []
        asked, mails = unread[-newest:], []
        if asked:
            what = "(UID INTERNALDATE BODY.PEEK[HEADER.FIELDS (SUBJECT FROM DATE MESSAGE-ID)])"
            status, data = client.uid("fetch", ",".join(asked), what)
            if status != "OK":
                raise imaplib.IMAP4.error("fetch")
            mails = sorted(_mails(data or [], asked, counted), key=lambda one: -one.came)
    finally:
        with contextlib.suppress(Exception):
            client.logout()
    return Found(unread, counted, mails, server, user)


# ------------------------------------------------------- the head of a mail ----


def _mails(data: list, asked: list[str], counted: str) -> Iterator[Mail]:
    for at, part in enumerate(data):
        if not isinstance(part, tuple):
            continue
        # Some servers name the mail behind its text.
        after = data[at + 1] if at + 1 < len(data) and isinstance(data[at + 1], bytes) else b""
        about = part[0] + b" " + after
        number = re.search(rb"\bUID (\d+)", about)
        uid = number[1].decode() if number else asked[0] if len(asked) == 1 else ""
        if not uid:
            continue
        head = _parsed(part[1])
        yield Mail(
            uid,
            _field(head, "Message-ID") or (f"{counted}.{uid}" if counted else uid),
            _field(head, "Subject") or "(no subject)",
            _field(head, "From") or "Unknown sender",
            _came(about, head),
        )


def _parsed(raw: bytes) -> Message:
    """A mail that doesn't say in which letters it is written is in UTF-8, or was sent by an older
    program on Windows. The Turkish ones are those of Western Europe but for Iceland's."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1254", "replace")
    return Parser(policy=policy.default).parsestr(text, headersonly=True)


def _field(head: Message, name: str) -> str:
    try:
        said = str(head.get(name) or "")
    except Exception:  # noqa: BLE001 - its parser gives up on some, and one mail kept out all others
        said = next((str(v) for k, v in head.raw_items() if k.lower() == name.lower()), "")
    said = said.encode("utf-8", "replace").decode("utf-8")
    # A terminal obeys some of these, and others make "moc.live" of a sender read "evil.com".
    return " ".join(re.sub(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", " ", said).split())


def _came(about: bytes, head: Message) -> float:
    """When it arrived, not when its sender claims to have written it: some write 2038 there, to stay
    on top."""
    with contextlib.suppress(ValueError, OverflowError, TypeError):
        came = imaplib.Internaldate2tuple(about)
        if came:
            return time.mktime(came)
        written = parsedate_to_datetime(_field(head, "Date"))
        if written.tzinfo is None:  # "-0000": in UTC, from a place it doesn't tell
            written = written.replace(tzinfo=timezone.utc)
        return min(time.time(), written.timestamp())
    return time.time()
