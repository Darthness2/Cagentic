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

Neither is a setting of `requests`: a proxy can be refused call by call, where one that is forgotten
is the same bug again, and the order of the addresses not at all. So `install()` puts itself in
front of the two functions that decide, and changes the answer for this computer only.
"""

from __future__ import annotations

import ipaddress
import socket
import sys
from typing import Any
from urllib.parse import urlparse

import requests.utils
import urllib3.util.connection

_should_bypass_proxies = requests.utils.should_bypass_proxies
_create_connection = urllib3.util.connection.create_connection
# Where something answered at "localhost", by port. A server in WSL may be at ::1 alone.
_answers_at: dict[int, str] = {}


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


def create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
    host, port = address
    if host.lower() != "localhost":
        return _create_connection(address, *args, **kwargs)
    first = _answers_at.get(port, "127.0.0.1")
    second = "::1" if first == "127.0.0.1" else "127.0.0.1"
    try:
        connection = _create_connection((first, port), *args, **kwargs)
        _answers_at[port] = first
    except OSError:
        connection = _create_connection((second, port), *args, **kwargs)
        _answers_at[port] = second
    return connection


def install() -> None:
    """For every request of this process. Calling it again changes nothing."""
    requests.utils.should_bypass_proxies = should_bypass_proxies
    if sys.platform == "win32":
        setattr(urllib3.util.connection, "create_connection", create_connection)
