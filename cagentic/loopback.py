"""Requests to this computer go straight there.

`requests` puts two things between Cagentic and a program on the same computer, and a local Ollama
had to get past both:

- The system's proxy. A browser never asks it for localhost. `requests` does, unless the person
  made an exception by hand, and the proxy then answers 403 or 502 for a computer it can't reach.
  With a proxy set in Windows, an Ollama that was running counted as switched off.
- On Windows, the wrong address first. "localhost" is ::1 and 127.0.0.1, Ollama listens at the
  second only, and `requests` tries one after the other. Elsewhere the first is refused at once.
  Windows asks a port that refused it again and again before it believes it, for two seconds, and
  they stood in front of every single request: the first word of a reply, each step of one that
  uses tools, each look at what is in memory. Browsers hide it by trying both addresses at once.
  With Ollama off it was four seconds before that could be said, so here it is asked only once.

Neither is a setting of `requests`: a proxy can be refused call by call, where one that is forgotten
is the same bug again, and the order of the addresses not at all. So `install()` puts itself in
front of the two functions that decide, and changes the answer for this computer only.

`Server` is the other end: what Cagentic itself listens with, the app's page and what Chrome
connects to.
"""

from __future__ import annotations

import errno
import ipaddress
import os
import socket
import socketserver
import sys
from http.server import ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import requests.utils
import urllib3.util.connection

_should_bypass_proxies = requests.utils.should_bypass_proxies
_create_connection = urllib3.util.connection.create_connection
_ADDRESSES = {
    "localhost": ("127.0.0.1", "::1"),
    "127.0.0.1": ("127.0.0.1",),
    "::1": ("::1",),
}
# Where something answered at "localhost", by port. A server in WSL may be at ::1 alone.
_answers_at: dict[int, str] = {}
# What listens on this computer is there at once, however busy it is: Windows itself picks up. This
# is for a Windows from before 2017, where `_ask_once` does nothing.
_PATIENCE = 0.5


class Server(ThreadingHTTPServer):
    # Makes a quick stop/start reliable when the old listener is in TIME_WAIT. Windows doesn't need
    # that, and the option means something else there: two programs may listen on the same port, and
    # which of them answers the window, or Chrome, is left to chance.
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if (exclusive := getattr(socket, "SO_EXCLUSIVEADDRUSE", None)) is not None:  # Windows
            self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        # Not HTTPServer's, which looks this computer up by name first. Where the network's name
        # server is slow or gone that takes up to half a minute, with the window or the terminal
        # waiting, for a name nobody uses.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), self.server_address[1]


def is_this_computer(name: str) -> bool:
    """Whether *name*, as it stands in a URL, is this computer whatever network it is in."""
    name = name.strip("[]").lower()
    if name in ("localhost", ""):
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def should_bypass_proxies(url: Any, no_proxy: str | None = None) -> bool:
    name = urlparse(url).hostname
    return (name is not None and is_this_computer(name)) or _should_bypass_proxies(url, no_proxy)


def _ask_once(sock: socket.socket) -> None:
    """Have Windows take the first refusal of this connection for an answer.

    It asked three times, half a second apart. So with Ollama off every page that shows models took
    a second to open, and the look at what is in memory gave up first: "slow", not "off".
    """
    if sys.platform == "win32":
        import ctypes

        # A TCP_INITIAL_RTO_PARAMETERS: the usual wait for an answer, and no SYN after the first.
        wish = (ctypes.c_ubyte * 4)(0xFF, 0xFF, 0xFE, 0)
        returned = ctypes.c_ulong()
        ctypes.WinDLL("ws2_32").WSAIoctl(
            ctypes.c_void_p(sock.fileno()),
            ctypes.c_ulong(0x98000011),  # SIO_TCP_INITIAL_RTO
            ctypes.byref(wish),
            ctypes.c_ulong(ctypes.sizeof(wish)),
            None,
            ctypes.c_ulong(0),
            ctypes.byref(returned),
            None,
            None,
        )


def _connect(
    address: tuple[str, int], patience: float, source_address: Any = None, options: Any = None
) -> socket.socket:
    """What urllib3 does for one address, with a socket that `_ask_once` had first."""
    sock = socket.socket(
        socket.AF_INET6 if ":" in address[0] else socket.AF_INET, socket.SOCK_STREAM
    )
    try:
        for option in options or ():
            sock.setsockopt(*option)
        _ask_once(sock)
        sock.settimeout(patience)
        if source_address:
            sock.bind(source_address)
        sock.connect(address)
    except OSError:
        sock.close()
        raise
    return sock


def create_connection(
    address: tuple[str, int],
    timeout: Any = None,
    source_address: Any = None,
    socket_options: Any = None,
) -> socket.socket:
    host, port = address
    addresses = _ADDRESSES.get(host.strip("[]").lower())
    if addresses is None:
        return _create_connection(address, timeout, source_address, socket_options)
    patience = min(timeout, _PATIENCE) if isinstance(timeout, (int, float)) else _PATIENCE
    for at in sorted(addresses, key=lambda a: a != _answers_at.get(port)):
        try:
            connection = _connect((at, port), patience, source_address, socket_options)
        except OSError:
            continue
        # The half second is for connecting. Left on the socket it was all the time there was to send
        # the request too, and copying a big model to an Ollama that had to wait for its disk broke off.
        settled = timeout is None or isinstance(timeout, (int, float))
        connection.settimeout(timeout if settled else socket.getdefaulttimeout())
        _answers_at[port] = at
        return connection
    raise ConnectionRefusedError(errno.ECONNREFUSED, f"nothing listens at {host}:{port}")


def install() -> None:
    """For every request of this process. Calling it again changes nothing."""
    requests.utils.should_bypass_proxies = should_bypass_proxies
    if sys.platform == "win32":
        setattr(urllib3.util.connection, "create_connection", create_connection)
