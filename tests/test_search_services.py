"""A search service with an interface for programs, in place of pages made for people.

Without one, `web_search` reads what DuckDuckGo and Bing show a browser, and DuckDuckGo shuts out a
program that asks ten times in a minute. The answers below have the shape that each service
documents (January 2027); none of them was asked for real.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import requests

from cagentic import config, search_services, web
from cagentic.command_utils import validate_config_value
from cagentic.tools import ToolContext, dispatch

ROW = {"title": "Lake News", "url": "https://lake.example/a", "content": "The lake is <b>low</b>."}
ANSWERS: dict[str, Any] = {
    "ollama": {"results": [ROW]},
    "tavily": {"results": [{**ROW, "published_date": "2026-11-02T08:00:00Z"}]},
    "brave": {
        "web": {
            "results": [
                {"title": "Lake News", "url": ROW["url"], "description": "The lake is <b>low</b>."}
            ]
        }
    },
    "searxng": {"results": [ROW, {"title": "no address"}, ROW]},
}
SETTINGS = {
    "ollama": {},
    "tavily": {"tavily_api_key": "tvly-0123456789abcdef"},
    "brave": {"brave_api_key": "BSA0123456789abcdef"},
    "searxng": {"searxng_url": "localhost:8080/"},
}


def settings(service: str) -> dict:
    return {"host": "http://localhost:11434", "search": {"service": service, **SETTINGS[service]}}


@pytest.fixture
def asked(monkeypatch):
    """What was asked, and what is answered: (status, body), or an error."""

    class Asked(list):
        answer: Any = (200, {})

    seen = Asked()

    def request(self, method, url, **kwargs):
        seen.append({"method": method, "url": url, **kwargs})
        if isinstance(seen.answer, Exception):
            raise seen.answer
        response = requests.Response()
        response.status_code, body = seen.answer
        response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    return seen


@pytest.mark.parametrize("service", ANSWERS)
def test_each_service_finds_pages(asked, service) -> None:
    asked.answer = (200, ANSWERS[service])
    found = search_services.chosen(settings(service))
    assert found is not None
    hits, failure = found.find("how low is the lake", 10)
    assert failure == ""
    day = "2026-11-02" if service == "tavily" else ""
    assert hits == [web.Hit("Lake News", "https://lake.example/a", "The lake is low.", day)]


def test_what_each_is_sent(asked) -> None:
    for service in ANSWERS:
        found = search_services.chosen(settings(service))
        assert found is not None
        found.find("lake", 50)
    ollama, tavily, brave, searxng = asked
    assert ollama["url"] == "http://localhost:11434/api/experimental/web_search"
    assert ollama["json"] == {"query": "lake", "max_results": 10}
    assert tavily["url"] == "https://api.tavily.com/search"
    assert tavily["headers"]["Authorization"] == "Bearer tvly-0123456789abcdef"
    assert tavily["json"]["max_results"] == 20
    assert brave["headers"]["X-Subscription-Token"] == "BSA0123456789abcdef"
    assert brave["params"] == {"q": "lake", "count": 20}
    assert searxng["url"] == "http://localhost:8080/search"
    assert searxng["params"] == {"q": "lake", "format": "json"}


@pytest.mark.parametrize(
    "service, status, said",
    [
        ("ollama", 401, "ollama signin"),
        ("ollama", 404, "too old"),
        ("tavily", 401, "doesn’t know this key"),
        ("tavily", 432, "used up"),
        ("brave", 429, "too many searches"),
        ("searxng", 403, "JSON"),
        ("brave", 500, "turned the search away (500)"),
    ],
)
def test_a_refusal_says_what_to_do(asked, service, status, said) -> None:
    asked.answer = (status, {"error": "no"})
    found = search_services.chosen(settings(service))
    assert found is not None
    hits, failure = found.find("lake", 10)
    assert hits == [] and said in failure


def test_an_answer_that_is_none(asked) -> None:
    found = search_services.chosen(settings("tavily"))
    assert found is not None
    for answer in ((200, b"<html>"), (200, []), (200, {"results": "x"})):
        asked.answer = answer
        assert found.find("lake", 10) == ([], "Tavily’s answer can’t be read")
    asked.answer = requests.ConnectionError("tvly-0123456789abcdef")
    assert found.find("lake", 10) == ([], "Tavily can’t be reached")


def test_when_it_fails_the_others_are_asked_and_the_answer_says_so(asked, monkeypatch) -> None:
    """A key that had run out looked like a web with nothing in it."""
    hit = web.Hit("Other", "https://other.example", "x", "")
    monkeypatch.setattr(web, "_ask_engines", lambda *a: ([hit], "DuckDuckGo", []))
    asked.answer = (432, {})
    out = web.search("lake", service=search_services.chosen(settings("tavily")))
    assert "used up, so DuckDuckGo and Bing were asked instead." in out
    assert "https://other.example" in out


def test_nothing_found_is_no_failure(asked, monkeypatch) -> None:
    monkeypatch.setattr(web, "_ask_engines", lambda *a: pytest.fail("asked the others as well"))
    asked.answer = (200, {"results": []})
    out = web.search("lake", service=search_services.chosen(settings("tavily")))
    assert out.startswith("(no results for")


def test_the_tool_asks_the_chosen_one(asked, tmp_path) -> None:
    asked.answer = (200, ANSWERS["tavily"])
    engine = type("Engine", (), {"config": settings("tavily")})()
    ctx = ToolContext(root=tmp_path, engine=engine)
    out = dispatch("web_search", {"query": "lake"}, ctx)
    assert out.startswith("1 result from Tavily") and "https://lake.example/a" in out


def test_none_is_taken_without_being_chosen() -> None:
    assert search_services.chosen({}) is None
    assert search_services.chosen({"search": {"tavily_api_key": "tvly-0123456789"}}) is None
    assert search_services.chosen({"search": {"service": "altavista"}}) is None
    assert search_services.chosen(config.defaults()) is None


def test_without_its_key_nothing_is_sent(asked) -> None:
    found = search_services.chosen({"search": {"service": "brave"}})
    assert found is not None
    assert found.find("lake", 10) == ([], "Brave Search has no key in Settings")
    assert not asked


def test_an_address_as_people_type_it() -> None:
    address = search_services.server_address
    assert address("localhost:8080") == "http://localhost:8080"
    assert address("https://search.example.org/search/") == "https://search.example.org"
    assert address("") == ""
    for wrong in ("ftp://x", "http://", "two words", "http://x:99999"):
        with pytest.raises(ValueError):
            address(wrong)
    assert validate_config_value("search.service", "bing")
    assert validate_config_value("search.service", "searxng") is None
    assert validate_config_value("search.searxng_url", "ftp://x")


def test_the_keys_are_secrets() -> None:
    for service in search_services.SERVICES:
        if service.needs == "key":
            assert config.is_secret_key(f"search.{search_services.place_of(service)}")
        elif service.needs:
            assert search_services.place_of(service) in config.defaults()["search"]
