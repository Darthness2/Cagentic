"""The way in for the iPhone app: an encrypted listener of its own, and the QR code that leads there.

Network access (`gateway.lan`) was paused because it is plain HTTP. This is what it was waiting for:

- everything goes through TLS, with a certificate this computer made itself (`self_signed.py`). The
  QR code holds the certificate's fingerprint, so the app knows this computer from the first
  connection on, and nobody in between can pass for it. That is why the app pairs by QR code only: a
  code typed into whatever answers on the network would be given to whoever answers;
- the code in it works once and for two minutes, and is traded for a key that belongs to that
  phone (`paired_devices.py`). The gateway's own key opens nothing here, and a browser neither;
- it answers callers from a private network and from Tailscale's range. A computer that hangs
  directly on the internet stays closed to it.

The listener takes every address of the computer, because those change: another Wi-Fi, Tailscale
started later. The phone finds the new one over mDNS (`discovery.py`) by the beginning of the
fingerprint, and away from home it uses the Tailscale address it heard when it was paired.
"""

from __future__ import annotations

import ipaddress
import logging
import ssl
import threading
from collections.abc import Callable
from http.server import HTTPServer
from typing import Any
from urllib.parse import quote, urlencode

from . import self_signed, tailnet
from .config import config_dir
from .discovery import ServiceAdvertiser, local_ipv4

_log = logging.getLogger(__name__)

PORT = 8743
_PORTS = range(PORT, PORT + 8)
CERTIFICATE = "phone-app.pem"

NO_PORT = "Cagentic couldn’t open a connection for the app. A security program may be blocking it."
NO_NETWORK = "This computer isn’t connected to a network."


def may_call(address: str) -> bool:
    """Whether a caller is in the same house, so to speak, or in the person's Tailscale network."""
    try:
        caller = ipaddress.ip_address(address.removeprefix("::ffff:").split("%")[0])
    except ValueError:
        return False
    return caller.is_private or caller.is_loopback or tailnet.in_range(str(caller))


class Door:
    """Keeps the listener open, and this computer's name on the network, while that is wanted.

    *listen* gets a port and the TLS settings, and returns a server that is bound to it.
    """

    LOOK = 20.0  # seconds between two looks at whether the address has changed

    def __init__(self, listen: Callable[[int, ssl.SSLContext], HTTPServer]) -> None:
        self._listen = listen
        self._lock = threading.Lock()
        self._server: HTTPServer | None = None
        self._stop: threading.Event | None = None
        self._advertiser: ServiceAdvertiser | None = None
        self._print = b""
        self._tailscale = ""
        self.wanted = False
        self.problem = ""

    @property
    def port(self) -> int:
        """Where it listens, 0 while it doesn't."""
        return int(self._server.server_address[1]) if self._server is not None else 0

    def open(self) -> None:
        with self._lock:
            self.wanted = True
            if self._server is not None:
                return
            self.problem = ""
            try:
                path = config_dir() / CERTIFICATE
                self._print = self_signed.kept(path)
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                context.load_cert_chain(path)
            except (OSError, ValueError) as exc:
                _log.warning("no certificate for the iPhone app: %s", exc)
                self.problem = NO_PORT
                return
            for port in _PORTS:
                try:
                    self._server = server = self._listen(port, context)
                    break
                except OSError as exc:
                    _log.info("port %s can't be used for the iPhone app: %s", port, exc)
            else:
                self.problem = NO_PORT
                return
            stop = self._stop = threading.Event()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        threading.Thread(
            target=self._watch, args=(stop,), name="cagentic-phone-app", daemon=True
        ).start()

    def close(self) -> None:
        with self._lock:
            self.wanted, self.problem = False, ""
            server, self._server = self._server, None
            stop, self._stop = self._stop, None
        if stop is not None:
            stop.set()
        self._say_goodbye()
        if server is not None:
            server.shutdown()
            server.server_close()

    def _watch(self, stop: threading.Event) -> None:
        while True:
            self._advertise(stop)
            if stop.wait(self.LOOK):
                return

    def _advertise(self, stop: threading.Event) -> None:
        here, known = local_ipv4(), self._advertiser
        if known is not None and known.running and known.address == here:
            return
        self._say_goodbye()
        if here is None:
            return
        try:
            advertiser = ServiceAdvertiser(port=self.port, txt={"id": self.id, "tls": "1"})
            if not stop.is_set() and advertiser.start():
                self._advertiser = advertiser
        except OSError:  # the app still has the address from the QR code
            _log.warning("could not advertise Cagentic over mDNS", exc_info=True)

    def _say_goodbye(self) -> None:
        advertiser, self._advertiser = self._advertiser, None
        if advertiser is not None:
            advertiser.stop()

    @property
    def id(self) -> str:
        """What the phone knows this computer by on the network. Public, like the certificate."""
        return self._print.hex()[:16]

    def addresses(self) -> list[str]:
        """Where a phone can reach this computer: at home first, then from anywhere. Asks
        Tailscale, which can take some seconds."""
        found = (local_ipv4(), tailnet.look().address)
        return [address for address in dict.fromkeys(found) if address]

    def link(self, name: str, code: str) -> str:
        """What the QR code says. The app opens it, also from the iPhone's own camera."""
        said = [("v", "1"), ("n", name[:40]), ("c", code), ("k", self._print.hex())]
        said += [("p", str(self.port)), *(("a", address) for address in self.addresses())]
        return "cagentic://pair?" + urlencode(said, quote_via=quote)

    def status(self) -> dict[str, Any]:
        """For the settings page."""
        problem = self.problem
        if self.port and not problem and local_ipv4() is None:
            problem = NO_NETWORK
        return {"on": self.wanted, "ready": bool(self.port), "problem": problem}
