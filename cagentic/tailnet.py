"""The way in over Tailscale: a second listener, on this computer's Tailscale address and no other.

A phone opens http://100.x.y.z:8700 and gets the same page as the window. Network access
(`gateway.lan`) stays paused because it is plain HTTP on whatever Wi-Fi the computer is in. Here the
same HTTP travels inside Tailscale's own encryption, and only devices of the person's Tailscale
network can reach the address at all. That holds only as long as nothing listens anywhere else, so:

- the address comes from the Tailscale program itself. 100.64.0.0/10 alone proves nothing: phone
  companies give such addresses to a laptop on a hotspot, and that network isn't encrypted;
- it is never "every interface", and a caller from outside that range is refused;
- being in the network isn't enough to get in. Others can be invited to one, so each device is
  paired with a code first and then holds a key of its own (`paired_devices.py`).

Tailscale may start after Cagentic, be signed out, or come back with another address, so a thread
looks again now and then. The trade: after Tailscale was started it takes up to a minute until the
phone gets through, and for that nothing has to be restarted or switched on twice.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import logging
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import HTTPServer
from typing import Any

from . import processes

_log = logging.getLogger(__name__)

_RANGE = ipaddress.ip_network("100.64.0.0/10")
_PATIENCE = 6.0  # seconds for Tailscale to answer
_MOST_PEERS = 16  # asked at once whether Cagentic is there

NOT_INSTALLED = "Tailscale isn’t installed on this computer. Get it from tailscale.com."
SIGNED_OUT = "Tailscale is signed out on this computer. Sign in there first."
NOT_RUNNING = "Tailscale isn’t connected on this computer. Turn it on there first."
NO_ANSWER = "Tailscale doesn’t answer on this computer. Open it and check that it is connected."

PORT_TAKEN = (
    "Something else uses this port on your Tailscale address. If that is a “tailscale serve” you "
    "set up, turn it off; otherwise choose another port under General and restart Cagentic."
)


@dataclass(frozen=True)
class Found:
    """This computer in its Tailscale network, or why it isn't in one."""

    address: str = ""
    names: tuple[str, ...] = ()
    problem: str = ""


def _places() -> list[str]:
    if os.name == "nt":
        roots = [os.environ.get(name) for name in ("ProgramFiles", "ProgramW6432")]
        return [os.path.join(root, "Tailscale", "tailscale.exe") for root in roots if root]
    if sys.platform == "darwin":  # the app has the command inside it, and on no PATH
        return ["/Applications/Tailscale.app/Contents/MacOS/Tailscale"]
    return []


def program() -> str | None:
    return next((p for p in _places() if os.path.isfile(p)), None) or processes.program("tailscale")


def in_range(address: str) -> bool:
    try:
        return ipaddress.ip_address(address) in _RANGE
    except ValueError:
        return False


def read_status(text: str) -> Found:
    """What `tailscale status --json` says about this computer."""
    try:
        said = json.loads(text)
    except ValueError:
        return Found(problem=NO_ANSWER)
    if not isinstance(said, dict):
        return Found(problem=NO_ANSWER)
    state = str(said.get("BackendState") or "")
    if state in ("NeedsLogin", "NeedsMachineAuth"):
        return Found(problem=SIGNED_OUT)
    if state != "Running":
        return Found(problem=NOT_RUNNING)
    own = said.get("Self")
    own = own if isinstance(own, dict) else {}
    given = own.get("TailscaleIPs") or said.get("TailscaleIPs") or []
    address = next((str(a) for a in given if in_range(str(a))), "")
    if not address:
        return Found(problem=NO_ANSWER)
    # "mete-pc.tail1234.ts.net.", of which the first part alone works as well.
    name = str(own.get("DNSName") or "").rstrip(".").lower()
    return Found(address, tuple(dict.fromkeys(n for n in (name, name.split(".")[0]) if n)))


def _ask(command: str, *more: str) -> str | None:
    """What `tailscale status` says, or None when it doesn't answer. Takes up to some seconds."""
    try:
        done = subprocess.run(
            [command, "status", "--json", *more],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_PATIENCE,
            # Or the Mac's app takes the call for a double click and opens its window.
            env={**processes.child_environment(), "TAILSCALE_BE_CLI": "1"},
            creationflags=processes.NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _log.info("Tailscale can't be asked: %s", exc)
        return None
    return done.stdout.decode("utf-8", "replace")


def look() -> Found:
    """Ask Tailscale for this computer's address."""
    command = program()
    if command is None:
        return Found(problem=NOT_INSTALLED)
    said = _ask(command, "--peers=false")
    return Found(problem=NO_ANSWER) if said is None else read_status(said)


def read_peers(text: str) -> list[tuple[str, str]]:
    """(address, name) of the person's own other devices that are connected right now.

    Somebody else's computer, shared into this network or invited to it, isn't theirs to switch to,
    and asking it would tell it that Cagentic runs here.
    """
    try:
        said = json.loads(text)
    except ValueError:
        return []
    if not isinstance(said, dict):
        return []
    own, peers = said.get("Self"), said.get("Peer")
    owner = own.get("UserID") if isinstance(own, dict) else None
    if not owner or not isinstance(peers, dict):
        return []
    found = []
    for peer in peers.values():
        if not isinstance(peer, dict) or not peer.get("Online") or peer.get("ShareeNode"):
            continue
        if peer.get("UserID") != owner or str(peer.get("OS") or "").lower() in ("ios", "android"):
            continue
        address = next((str(a) for a in peer.get("TailscaleIPs") or [] if in_range(str(a))), "")
        if address:
            found.append((address, str(peer.get("HostName") or address)))
    return found


def read_phone(text: str, address: str) -> str:
    """Who the phone or tablet at *address* is for Tailscale, or "" for anything else.

    Tailscale only lets a packet in from an address if the device that holds its key sent it, so
    this can't be claimed. Phones only, and the person's own: there every program is shut off from
    the others, where on a computer any of them could ask in the browser's name.
    """
    try:
        said = json.loads(text)
    except ValueError:
        return ""
    own, peers = (said.get("Self"), said.get("Peer")) if isinstance(said, dict) else (None, None)
    owner = own.get("UserID") if isinstance(own, dict) else None
    if not owner or not isinstance(peers, dict):
        return ""
    for peer in peers.values():
        if not isinstance(peer, dict) or peer.get("UserID") != owner or peer.get("ShareeNode"):
            continue
        if str(peer.get("OS") or "").lower() not in ("ios", "android"):
            continue
        if address in (peer.get("TailscaleIPs") or []):
            return str(peer.get("ID") or "")
    return ""


def phone_at(address: str) -> str:
    command = program() if in_range(address) else None
    return read_phone(_ask(command) or "", address) if command else ""


def peers() -> list[tuple[str, str]]:
    command = program()
    return read_peers(_ask(command) or "") if command else []


def _presence(address: str, port: int, host: str) -> dict[str, Any] | None:
    """What the Cagentic at *address* says of itself, or None without one."""
    call = http.client.HTTPConnection(address, port, timeout=3)
    try:
        call.request("GET", "/api/presence", headers={"Host": host})
        said = json.loads(call.getresponse().read(65536))
        return said if isinstance(said, dict) and said.get("app") == "cagentic" else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        call.close()


def other_computers(ports: Sequence[int]) -> list[dict[str, str]]:
    """The person's other computers on which a phone gets through to Cagentic: name and address."""

    def ask(peer: tuple[str, str]) -> dict[str, str] | None:
        address, name = peer
        for port in ports:
            said = _presence(address, port, f"{address}:{port}")
            if said is not None:
                name = str(said.get("name") or name)[:64]
                return {"name": name, "url": f"http://{address}:{port}"}
        return None

    asked = peers()[:_MOST_PEERS]
    if not asked:
        return []
    with ThreadPoolExecutor(len(asked), "cagentic-computers") as pool:
        found = [one for one in pool.map(ask, asked) if one]
    return sorted(found, key=lambda one: one["name"].lower())


def _still_ours(address: str) -> bool:
    """Whether *address* is one of this computer's right now. Cheap: nothing is started or sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind((address, 0))
        except OSError:
            return False
    return True


def leads_here(address: str, port: int) -> bool:
    """Whether Cagentic answers at *address* without a listener of its own there.

    `tailscale serve --tcp=8700` does that. Tailscale then holds the port on that address itself and
    hands each call on to 127.0.0.1, so ours couldn't be opened, although all was well.
    """
    return _presence(address, port, "localhost") is not None


class Door:
    """Keeps a listener on the Tailscale address for as long as the person wants one.

    *listen* gets the address and returns a server that is bound to it. *open_already* says whether
    the gateway can be reached there without one. In that case every call comes from this computer
    itself, and nobody can tell which device it is from, so *beside* opens a small listener that can.
    """

    SOON, LATER = 15.0, 60.0

    def __init__(
        self,
        listen: Callable[[str], HTTPServer],
        open_already: Callable[[str], bool],
        beside: Callable[[str], HTTPServer],
    ) -> None:
        self._listen, self._open_already, self._listen_beside = listen, open_already, beside
        self._beside: HTTPServer | None = None
        self._lock = threading.Lock()
        self._server: HTTPServer | None = None
        self._found = Found()
        self._stop: threading.Event | None = None  # the watching thread's; None while it's shut
        self.problem = ""

    @property
    def wanted(self) -> bool:
        return self._stop is not None

    @property
    def address(self) -> str:
        """Where a phone gets through right now; "" while it can't."""
        return self._found.address if self.wanted else ""

    @property
    def ticket_address(self) -> str:
        """Where a phone shows which one it is, when its calls reach us through somebody else."""
        beside = self._beside
        return f"http://{self.address}:{beside.server_address[1]}" if beside else ""

    @property
    def names(self) -> frozenset[str]:
        """What a phone may call this computer in the address it opens."""
        found = self._found
        return frozenset((found.address, *found.names)) if self.address else frozenset()

    def open(self, wait: bool = False) -> None:
        """Let phones in. With *wait* the first look has been taken when this returns."""
        if self._stop is not None:
            return
        stop = self._stop = threading.Event()
        if wait:
            self._check(stop)
        threading.Thread(
            target=self._watch, args=(stop, wait), name="cagentic-tailscale", daemon=True
        ).start()

    def close(self) -> None:
        stop, self._stop = self._stop, None
        if stop is not None:
            stop.set()
        with self._lock:
            self._shut()
            self.problem = ""

    def _watch(self, stop: threading.Event, looked: bool) -> None:
        pause = self.SOON
        if not looked:
            self._check(stop)
        while not stop.wait(pause):
            self._check(stop)
            pause = self.SOON if self._found.address else min(pause * 2, self.LATER)

    def _check(self, stop: threading.Event) -> None:
        now = self._found.address
        if now and _still_ours(now) and (self._server is not None or self._open_already(now)):
            return
        found = look()
        with self._lock:
            if stop.is_set():  # switched off while Tailscale was asked
                return
            self._shut()
            self.problem = found.problem
            if not found.address:
                return
            try:
                self._server = server = self._listen(found.address)
            except OSError as exc:
                if not self._open_already(found.address):
                    _log.warning("can't listen on the Tailscale address: %s", exc)
                    self.problem = PORT_TAKEN
                    return
                with contextlib.suppress(OSError):  # without it a lost key takes a code again
                    self._beside = beside = self._listen_beside(found.address)
                    threading.Thread(target=beside.serve_forever, daemon=True).start()
            else:
                threading.Thread(target=server.serve_forever, daemon=True).start()
            self._found = found

    def _shut(self) -> None:
        servers = (self._server, self._beside)
        self._server = self._beside = None
        self._found = Found()
        for server in servers:
            if server is None:
                continue
            try:
                server.shutdown()
                server.server_close()
            except OSError:
                _log.debug("error closing the Tailscale listener", exc_info=True)

    def status(self, port: int) -> dict[str, Any]:
        """For the settings page."""
        address = self.address
        return {
            "on": self.wanted,
            "url": f"http://{address}:{port}" if address else "",
            "problem": self.problem if self.wanted else "",
        }
