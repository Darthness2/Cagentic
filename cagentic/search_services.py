"""The search services a person can choose, besides reading DuckDuckGo's and Bing's pages.

Without one, a search reads the result pages made for people (`web.py`). That needs no account and
breaks easily: DuckDuckGo takes a program that asks ten times in a minute for a robot, which is
what one deep research does. A service with an interface for programs doesn't.

- Ollama: the local Ollama passes a search on for the account it is signed in with, so there is no
  key to copy. Models can run without that account; only the search needs it.
- Tavily and Brave: a key from their site. Both give some searches a month for nothing.
- SearXNG: a search server of one's own. No key and no company, and somebody has to run it.

What is searched for goes to the service that is chosen. That is why none is ever taken without
being asked for, not even an Ollama that is signed in already. When the chosen one fails, the
search goes on with DuckDuckGo and Bing, and the result says so: a key that ran out must not look
like a web with nothing in it.
"""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Callable
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import requests

from . import web

logger = logging.getLogger(__name__)

_SECONDS = 25.0


class Service(NamedTuple):
    id: str
    name: str
    needs: str  # "key", "address" or ""
    about: str
    link: str  # where the key, the account or the program comes from


SERVICES: tuple[Service, ...] = (
    Service(
        "ollama",
        "Ollama",
        "",
        "Uses the Ollama account this computer is signed in with. No key needed.",
        "https://docs.ollama.com/capabilities/web-search",
    ),
    Service(
        "tavily",
        "Tavily",
        "key",
        "Made for AI assistants. 1,000 free searches a month, no card needed.",
        "https://app.tavily.com",
    ),
    Service(
        "brave",
        "Brave Search",
        "key",
        "Brave\u2019s own index of the web. $5 of free use a month, about 1,000 searches.",
        "https://api-dashboard.search.brave.com",
    ),
    Service(
        "searxng",
        "SearXNG",
        "address",
        "A search server you run yourself. It needs the JSON format switched on.",
        "https://docs.searxng.org",
    ),
)
BY_ID = {service.id: service for service in SERVICES}


class Chosen(NamedTuple):
    """A service with what it takes to ask it."""

    service: Service
    secret: str  # its key, or the address of a server of one's own

    @property
    def name(self) -> str:
        return self.service.name

    def find(self, query: str, limit: int, verify: bool = True) -> tuple[list[web.Hit], str]:
        """What it finds, or why there is nothing ("" when there simply is nothing)."""
        if self.service.needs and not self.secret:
            return [], f"{self.name} has no {self.service.needs} in Settings"
        return _ASK[self.service.id](self.secret, query, limit, verify)


def chosen(cfg: Any) -> Chosen | None:
    """The service in the settings, or None for DuckDuckGo and Bing."""
    from .providers import ollama_host

    raw = cfg.get("search") if isinstance(cfg, dict) else None
    settings = raw if isinstance(raw, dict) else {}
    service = BY_ID.get(str(settings.get("service") or ""))
    if service is None:
        return None
    if service.id == "ollama":
        return Chosen(service, ollama_host(cfg))
    secret = str(settings.get(place_of(service)) or "").strip()
    if service.needs == "address":
        with contextlib.suppress(ValueError):  # `/set` and config.json keep it as it was typed
            secret = server_address(secret)
    return Chosen(service, secret)


def place_of(service: Service) -> str:
    """Where in the "search" settings its key or address is kept. "" when it needs neither."""
    return {"key": f"{service.id}_api_key", "address": f"{service.id}_url"}.get(service.needs, "")


def as_pasted(service: Service, pasted: str) -> str:
    """Its key or address, from what somebody pasted. ValueError with a sentence for neither."""
    from .providers import looks_like_a_key, pasted_key

    if service.needs == "address":
        return server_address(pasted)
    key = pasted_key(pasted)
    if key and not looks_like_a_key(key):
        raise ValueError(
            f"That doesn\u2019t look like a {service.name} key. Copy it again and paste only the key."
        )
    return key


def server_address(typed: str) -> str:
    """The address of a SearXNG, from what somebody typed. ValueError when it can't be one."""
    text = typed.strip().rstrip("/")
    if not typed.strip():
        return ""
    if "://" not in text:
        text = "http://" + text
    try:
        parts = urlsplit(text)
        fine = parts.scheme in ("http", "https") and bool(parts.hostname) and text[-1] != ":"
        parts.port  # raises for one above 65535
    except ValueError:
        fine = False
    if not fine or re.search(r"\s", text):
        raise ValueError("That isn\u2019t an address. It looks like http://localhost:8080.")
    return text.removesuffix("/search")


def check(found: Chosen, verify: bool = True) -> str:
    """One search to see whether it works: "" or what is wrong, as a sentence."""
    hits, failure = found.find("Wikipedia", 1, verify)
    if failure:
        return failure + "."
    return "" if hits else f"{found.name} answered, and found nothing at all."


def _ask(
    name: str, method: str, url: str, verify: bool, refused: dict[int, str], **request: Any
) -> tuple[Any, str]:
    """The JSON that a service answers, or why there is none, without a full stop."""
    call = None
    try:
        with web._within(_SECONDS, verify) as (session, call):
            r = session.request(method, url, timeout=15, verify=verify, **request)
    except requests.RequestException as exc:
        logger.warning("web_search: the request to %s failed", name, exc_info=exc)
        if (call and call.ended) or isinstance(exc, requests.exceptions.Timeout):
            return None, f"{name} took too long to answer"
        return None, f"{name} can\u2019t be reached"
    if r.status_code != 200:
        # Never the answer itself in the log: some repeat the key that was sent.
        logger.warning("web_search: %s answered HTTP %s", name, r.status_code)
        why = refused.get(r.status_code) or (
            f"{name} says there were too many searches"
            if r.status_code == 429
            else f"{name} turned the search away ({r.status_code})"
        )
        return None, why
    try:
        return r.json(), ""
    except ValueError:
        return None, f"{name}\u2019s answer can\u2019t be read"


def _hits(
    name: str, rows: Any, text: Callable[[dict], Any], day: str = ""
) -> tuple[list[web.Hit], str]:
    if not isinstance(rows, list):
        return [], f"{name}\u2019s answer can\u2019t be read"
    found, seen = [], set()
    for row in rows:
        url = str(row.get("url") or "") if isinstance(row, dict) else ""
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        title = web._clean(str(row.get("title") or "")) or url
        when = re.match(r"\d{4}-\d{2}-\d{2}", str(row.get(day) or "")) if day else None
        found.append(web.Hit(title, url, web._clean(str(text(row) or "")), when[0] if when else ""))
    return found, ""


def _ollama(host: str, query: str, limit: int, verify: bool) -> tuple[list[web.Hit], str]:
    data, why = _ask(
        "Ollama",
        "POST",
        f"{host}/api/experimental/web_search",
        verify,
        {
            401: "Ollama isn\u2019t signed in, run \u201collama signin\u201d in a terminal",
            403: "Ollama\u2019s cloud features are switched off on this computer",
            404: "This Ollama is too old to search the web, and needs an update",
        },
        json={"query": query, "max_results": min(limit, 10)},
    )
    return ([], why) if why else _hits("Ollama", _part(data, "results"), lambda r: r.get("content"))


def _tavily(key: str, query: str, limit: int, verify: bool) -> tuple[list[web.Hit], str]:
    spent = "The searches of this Tavily key are used up"
    data, why = _ask(
        "Tavily",
        "POST",
        "https://api.tavily.com/search",
        verify,
        {401: "Tavily doesn\u2019t know this key", 432: spent, 433: spent},
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "max_results": min(limit, 20), "search_depth": "basic"},
    )
    if why:
        return [], why
    return _hits("Tavily", _part(data, "results"), lambda r: r.get("content"), "published_date")


def _brave(key: str, query: str, limit: int, verify: bool) -> tuple[list[web.Hit], str]:
    data, why = _ask(
        "Brave Search",
        "GET",
        "https://api.search.brave.com/res/v1/web/search",
        verify,
        {
            401: "Brave Search doesn\u2019t know this key",
            402: "The searches of this Brave Search key are used up",
            422: "Brave Search doesn\u2019t know this key",  # what it says to one of the wrong shape
        },
        headers={"X-Subscription-Token": key, "Accept": "application/json"},
        params={"q": query, "count": min(limit, 20)},
    )
    if why:
        return [], why
    # No "web" at all is its way to say that it found nothing.
    return _hits(
        "Brave Search",
        _part(_part(data, "web") or {}, "results") or [],
        lambda r: r.get("description"),
        "page_age",
    )


def _searxng(address: str, query: str, limit: int, verify: bool) -> tuple[list[web.Hit], str]:
    data, why = _ask(
        "SearXNG",
        "GET",
        f"{address}/search",
        verify,
        {
            403: "SearXNG doesn\u2019t give out JSON, add \u201cjson\u201d to search.formats in its settings.yml"
        },
        params={"q": query, "format": "json"},
    )
    if why:
        return [], why
    return _hits("SearXNG", _part(data, "results"), lambda r: r.get("content"), "publishedDate")


def _part(data: Any, name: str) -> Any:
    return data.get(name) if isinstance(data, dict) else None


_ASK: dict[str, Callable[[str, str, int, bool], tuple[list[web.Hit], str]]] = {
    "ollama": _ollama,
    "tavily": _tavily,
    "brave": _brave,
    "searxng": _searxng,
}
