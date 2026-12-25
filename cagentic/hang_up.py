"""One HTTP request that another thread can end.

`requests` can't be interrupted: the call sits in a socket read until the server answers. For
Ollama that is minutes, because it answers a load only once the model is in memory. So until Dec
2026 a Cancel pressed meanwhile was only noted, and a 36 GB model went on loading for nobody.

Shutting the socket down ends the read at once, and Ollama watches its connections: it drops a
load within milliseconds. The socket is picked up from urllib3 as soon as it is connected, so
everything `requests` does for an ordinary call (proxies, https, a password in the address) stays.

A chat's Stop needs the same, but its requests are made far below the code that knows about Stop:
by the agent loop, through any of the providers' clients. So a turn puts its thread `on()` a call,
and requests made there go over it: `post()` here, and the sessions given to `listen()`.
"""

from __future__ import annotations

import contextlib
import socket
import threading
from collections.abc import Iterator
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool


class Call:
    """`post()` as `requests.post`; `hang_up()` ends it from any thread, whenever it comes."""

    def __init__(self) -> None:
        self.ended = False
        self.adapter: HTTPAdapter | None = None  # `listen()`'s, kept for its open connection
        self._over = threading.Event()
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
        self._over.set()

    def wait(self, seconds: float) -> bool:
        """Sleep, but not on after `hang_up()`. Whether that has come."""
        return self._over.wait(seconds)

    def connected(self, sock: Any) -> None:
        with self._lock:
            self._socket = sock
            if self.ended:  # it came while we were connecting
                _shut(sock)


_here = threading.local()


def current() -> Call | None:
    """The call this thread is on, if any."""
    return getattr(_here, "call", None)


@contextlib.contextmanager
def on(call: Call) -> Iterator[None]:
    """Put this thread on *call*: once it is hung up, no request made here goes on or begins."""
    before = current()
    _here.call = call
    try:
        yield
    finally:
        _here.call = before


def post(url: str, **kwargs: Any) -> requests.Response:
    """`requests.post`, over the call this thread is on."""
    call = current()
    return requests.post(url, **kwargs) if call is None else call.post(url, **kwargs)


def stopped() -> bool:
    """Whether a request failed here because somebody hung up, not because something broke."""
    call = current()
    return call is not None and call.ended


def listen(session: requests.Session) -> None:
    """The same for a client that keeps a session of its own, as the cloud ones do."""
    if not isinstance(session.get_adapter("https://"), _Switch):
        switch = _Switch()
        session.mount("http://", switch)
        session.mount("https://", switch)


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


class _Switch(HTTPAdapter):
    """Each request goes over its thread's call, or the ordinary way when there is none."""

    def send(self, request: Any, *args: Any, **kwargs: Any) -> requests.Response:
        call = current()
        if call is None:
            return super().send(request, *args, **kwargs)
        if call.ended:
            raise requests.ConnectionError("hung up")
        if call.adapter is None:
            call.adapter = _Adapter(call)
        return call.adapter.send(request, *args, **kwargs)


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
