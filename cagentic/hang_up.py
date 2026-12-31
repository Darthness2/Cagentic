"""One HTTP request that another thread can end.

`requests` can't be interrupted: the call sits in a socket read until the server answers. For
Ollama that is minutes, because it answers a load only once the model is in memory. So until Dec
2026 a Cancel pressed meanwhile was only noted, and a 36 GB model went on loading for nobody.

Shutting the socket down tells the server, and Ollama watches its connections: it drops a load
within milliseconds. On Linux and macOS it also ends the read. Windows leaves the thread that is
reading where it is until the server closes its side, so the read itself looks up every moment
(`_watched`). The socket is picked up from urllib3 as soon as it is connected, so everything
`requests` does for an ordinary call (proxies, https, a password in the address) stays.

A chat's Stop needs the same, but its requests are made far below the code that knows about Stop:
by the agent loop, through any of the providers' clients. So a turn puts its thread `on()` a call,
and requests made there go over it: `post()` here, and the sessions given to `listen()`.

Work that nobody sits waiting for (a routine, a helper in the background) goes over an `Errand`:
the same, and a person's message always goes before it.
"""

from __future__ import annotations

import contextlib
import socket
import ssl
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.util.ssl_ import create_urllib3_context

from . import loopback


class Call:
    """`post()` as `requests.post`; `hang_up()` ends it from any thread, whenever it comes."""

    def __init__(self) -> None:
        self.ended = False
        self.why = ""  # it was hung up, where somebody has to be told
        self.adapter: HTTPAdapter | None = None  # `listen()`'s, kept for its open connection
        self._over = threading.Event()
        self._lock = threading.Lock()
        # One, as a rule. Helpers that work side by side make their requests over the same call.
        self._sockets: weakref.WeakSet[socket.socket] = weakref.WeakSet()

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        """After `hang_up()` this, and reading what it returned, raises a RequestException."""
        if self.ended:
            raise requests.ConnectionError("hung up")
        with requests.Session() as session:
            adapter = _Adapter(self)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            return session.post(url, **kwargs)

    def send(self, request: Any, *args: Any, **kwargs: Any) -> requests.Response:
        """The same for a request that a session has prepared, see `listen()`."""
        if self.ended:
            raise requests.ConnectionError("hung up")
        if self.adapter is None:
            checked = kwargs.get("verify") is not False  # see `trusted`
            self.adapter = Trusting(self) if checked else _Adapter(self)
        return self.adapter.send(request, *args, **kwargs)

    def hang_up(self) -> None:
        with self._lock:
            self.ended = True
            self._cut()
        self._over.set()

    def cut(self) -> None:
        """End the request that is under way, and leave the call open for the next one."""
        with self._lock:
            self._cut()

    def wait(self, seconds: float) -> bool:
        """Sleep, but not on after `hang_up()`. Whether that has come."""
        return self._over.wait(seconds)

    def connected(self, sock: Any) -> None:
        with self._lock:
            self._sockets.add(sock)
            if self.ended:  # it came while we were connecting
                self._cut()

    def holds(self, sock: Any) -> bool:
        """Is this one of its connections, and not hung up on?"""
        return sock in self._sockets

    def _cut(self) -> None:
        for sock in list(self._sockets):
            _shut(sock)
        self._sockets.clear()


class Errand(Call):
    """The call for something nobody sits waiting for, asked of *model*.

    A local model answers one request after the other, so a message would have to wait for
    whatever is being asked here. `make_way()` hangs up on that, and it is asked again as soon as
    *busy* says no more. *ready* is looked at before each request: an errand never loads its model,
    because that can push out the one somebody is using.
    """

    def __init__(
        self, model: str, busy: Callable[[], bool], ready: Callable[[], bool] = lambda: True
    ) -> None:
        super().__init__()
        self.model = model
        self._busy = busy
        self._ready = ready
        self._ways = 0  # how often it has made way
        # How often that was when this thread's request began. Several can be under way at once.
        self._began = threading.local()

    def make_way(self) -> None:
        with self._lock:
            self._ways += 1
            self._cut()

    def connected(self, sock: Any) -> None:
        super().connected(sock)
        with self._lock:
            if self._ways != getattr(self._began, "ways", self._ways):
                _shut(sock)  # it came while we were connecting
                self._sockets.discard(sock)

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        return self._when_free(lambda: super(Errand, self).post(url, **kwargs))

    def send(self, request: Any, *args: Any, **kwargs: Any) -> requests.Response:
        return self._when_free(lambda: super(Errand, self).send(request, *args, **kwargs))

    def _when_free(self, ask: Callable[[], requests.Response]) -> requests.Response:
        while True:
            while True:
                self._began.ways = ways = self._ways  # before the look: who comes after it cuts
                if not self._busy() or self.wait(0.1):
                    break
            if not self.ended and not self._ready():
                self.hang_up()
            try:
                response = ask()
                response.content  # all of it, a stream too: from here on it can't be asked again
                return response
            except requests.RequestException:
                if self.ended or self._ways == ways:
                    raise


# The call that an engine's turn is on. Tools can run on threads of their own, and one of them can
# ask a model something: see `fork_subagent`.
turns: weakref.WeakKeyDictionary[Any, Call] = weakref.WeakKeyDictionary()

_here = threading.local()


def current() -> Call | None:
    """The call this thread is on, if any."""
    return getattr(_here, "call", None)


@contextlib.contextmanager
def on(call: Call | None) -> Iterator[None]:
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


def get(url: str, **kwargs: Any) -> requests.Response:
    """`requests.get` for an address on the internet, whose certificate is checked: `trusted()`."""
    with requests.Session() as session:
        listen(session)
        return session.get(url, **kwargs)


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


# The longest a hang-up goes unnoticed where shutting the socket down doesn't end the read.
_GLANCE = 0.1
# Between two of those glances it takes this long only when the computer has been asleep.
SLEPT = 30.0


class _Patience:
    """How long to wait for the next piece of an answer: *limit* seconds without a word.

    On Windows the clock goes on while the computer sleeps. A reply that was being written when the
    lid was closed ended as soon as it was opened, because the model had said nothing for hours. A
    model on this computer slept as well, and goes on. A server elsewhere has given up long ago.
    """

    def __init__(self, limit: float, sock: socket.socket) -> None:
        self._left, self._looked = limit, time.monotonic()
        try:
            self._slept_too = loopback.is_this_computer(str(sock.getpeername()[0]))
        except (OSError, IndexError):
            self._slept_too = False

    def left(self) -> float:
        since, self._looked = self._looked, time.monotonic()
        if self._looked - since < SLEPT or not self._slept_too:
            self._left -= self._looked - since
        return self._left


def _watched(kind: type, call: Call) -> type:
    """The socket class *kind*, waiting for data in short turns between which it sees a hang-up."""

    class Watched(kind):
        __slots__ = ()  # an open socket is turned into one, which takes the same layout

        def recv_into(self, *args: Any, **kwargs: Any) -> int:
            limit = self.gettimeout()
            if limit == 0:
                return super().recv_into(*args, **kwargs)
            patience = None if limit is None else _Patience(limit, self)
            try:
                while call.holds(self):
                    left = _GLANCE if patience is None else patience.left()
                    self.settimeout(min(_GLANCE, max(left, 0.001)))
                    try:
                        return super().recv_into(*args, **kwargs)
                    except TimeoutError:
                        if patience is not None and patience.left() <= 0:
                            raise
                raise ConnectionAbortedError("hung up")
            finally:
                with contextlib.suppress(OSError):  # closed meanwhile
                    self.settimeout(limit)

    return Watched


def _shut(sock: socket.socket) -> None:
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


@lru_cache(maxsize=1)
def trusted() -> Any:
    """The certificates this computer trusts, to which `requests` adds its own list.

    An antivirus program, a school or an office that reads https on its way adds its certificate
    to the computer, and only there. Every browser takes it; here each page, and each message to a
    cloud model, failed. Not for a request with `verify=False`: this one object serves them all.
    """
    context = create_urllib3_context()
    with contextlib.suppress(ssl.SSLError):  # one damaged certificate in the store of Windows
        context.load_default_certs()
    return context


# Have the system say something on a connection that has been quiet for this many seconds. A router
# forgets one after a few minutes, a model can think for longer, and nobody would notice: the reply
# never came. (macOS has another name for the first.)
_QUIET = 45
_KEEP_ALIVE = [
    *HTTPConnection.default_socket_options,
    (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    *(
        (socket.IPPROTO_TCP, getattr(socket, name), _QUIET)
        for name in (
            "TCP_KEEPALIVE" if sys.platform == "darwin" else "TCP_KEEPIDLE",
            "TCP_KEEPINTVL",
        )
        if hasattr(socket, name)
    ),
]


class _Trusts(HTTPAdapter):
    """For the services on the internet."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        kwargs |= {"ssl_context": trusted(), "socket_options": _KEEP_ALIVE}
        super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, proxy: str, **kwargs: Any) -> Any:
        kwargs |= {"ssl_context": trusted(), "socket_options": _KEEP_ALIVE}
        return super().proxy_manager_for(proxy, **kwargs)


class Trusting(_Trusts, _Adapter):
    """A call's adapter for requests whose certificates are checked, which is nearly all."""


class _Switch(_Trusts):
    """Each request goes over its thread's call, or the ordinary way when there is none."""

    def send(self, request: Any, *args: Any, **kwargs: Any) -> requests.Response:
        call = current()
        if call is None:
            return super().send(request, *args, **kwargs)
        return call.send(request, *args, **kwargs)


def _pools_for(call: Call) -> dict[str, type[HTTPConnectionPool]]:
    """urllib3's own pools, except that their connections report their socket to *call*."""

    def watch(sock: Any) -> None:
        sock.__class__ = _watched(type(sock), call)
        call.connected(sock)

    class Plain(HTTPConnection):
        def connect(self) -> None:
            super().connect()
            watch(self.sock)

    class Secure(HTTPSConnection):
        def connect(self) -> None:
            super().connect()
            watch(self.sock)

    class PlainPool(HTTPConnectionPool):
        ConnectionCls = Plain

    class SecurePool(HTTPSConnectionPool):
        ConnectionCls = Secure

    return {"http": PlainPool, "https": SecurePool}
