"""One HTTP request that another thread can end.

`requests` can't be interrupted: the call sits in a socket read until the server answers. For
Ollama that is minutes, because it answers a load only once the model is in memory. So until Dec
2026 a Cancel pressed meanwhile was only noted, and a 36 GB model went on loading for nobody.

Shutting the socket down ends the read at once, and Ollama watches its connections: it drops a
load within milliseconds. The socket is picked up from urllib3 as soon as it is connected, so
everything `requests` does for an ordinary call (proxies, https, a password in the address) stays.
"""

from __future__ import annotations

import contextlib
import socket
import threading
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool


class Call:
    """`post()` as `requests.post`; `hang_up()` ends it from any thread, whenever it comes."""

    def __init__(self) -> None:
        self.ended = False
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        """After `hang_up()` this, and reading what it returned, raises a RequestException."""
        if self.ended:
            raise requests.ConnectionError("hung up")
        with requests.Session() as session:
            adapter = _Adapter(self)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            return session.post(url, **kwargs)

    def hang_up(self) -> None:
        with self._lock:
            self.ended = True
            _shut(self._socket)

    def connected(self, sock: Any) -> None:
        with self._lock:
            self._socket = sock
            if self.ended:  # it came while we were connecting
                _shut(sock)


def _shut(sock: socket.socket | None) -> None:
    if sock is not None:
        with contextlib.suppress(OSError):  # it has ended by itself
            sock.shutdown(socket.SHUT_RDWR)


class _Adapter(HTTPAdapter):
    def __init__(self, call: Call) -> None:
        self._pools = _pools_for(call)
        super().__init__()

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = self._pools

    def proxy_manager_for(self, proxy: str, **kwargs: Any) -> Any:
        manager = super().proxy_manager_for(proxy, **kwargs)
        if not proxy.lower().startswith("socks"):  # that one brings connections of its own
            manager.pool_classes_by_scheme = self._pools
        return manager


def _pools_for(call: Call) -> dict[str, type[HTTPConnectionPool]]:
    """urllib3's own pools, except that their connections report their socket to *call*."""

    class Plain(HTTPConnection):
        def connect(self) -> None:
            super().connect()
            call.connected(self.sock)

    class Secure(HTTPSConnection):
        def connect(self) -> None:
            super().connect()
            call.connected(self.sock)

    class PlainPool(HTTPConnectionPool):
        ConnectionCls = Plain

    class SecurePool(HTTPSConnectionPool):
        ConnectionCls = Secure

    return {"http": PlainPool, "https": SecurePool}
