"""web_search regressions.

DuckDuckGo sometimes answers with an anti-bot "anomaly" interstitial carrying
no results at all. The search tool posts to its HTML form first, then falls
back to Bing's structured RSS feed when that provider is challenged or down.

The fixtures below are trimmed from live responses captured on 2026-08-13 —
both the 202 interstitial and a real 200 result page — so the parser is pinned
against DuckDuckGo's actual markup rather than a guess at it.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import requests

from cagentic import web
from cagentic.tools import ToolContext, t_web_search

# A result block, verbatim in structure from the live page.
_RESULT = """
  <div class="result results_links results_links_deep web-result ">
    <div class="links_main links_deep result__body">
      <h2 class="result__title">
        <a rel="nofollow" class="result__a" href="{url}">{title}</a>
      </h2>
      <div class="result__extras">
        <div class="result__extras__url">
          <a class="result__url" href="{url}">{display}</a>
        </div>
      </div>
      <a class="result__snippet" href="{url}">{snippet}</a>
    </div>
  </div>
"""

_RESULTS_PAGE = (
    "<html><body>"
    + "".join(
        _RESULT.format(url=u, title=t, display=u, snippet=s)
        for u, t, s in [
            (
                "https://developers.openai.com/api/docs/pricing",
                "Pricing - OpenAI API",
                "Latest <b>pricing</b> for the API.",
            ),
            (
                "https://realpython.com/async-io-python/",
                "Python&#x27;s asyncio: A Hands-On Walkthrough",
                "A tour of async/await.",
            ),
            ("https://example.com/third", "Third", "Third snippet."),
        ]
    )
    + "</body></html>"
)

# The 202 body: an interstitial that names itself and carries zero results.
_CHALLENGE_PAGE = """<!DOCTYPE html><html><head><title>DuckDuckGo</title></head>
<body><div class="anomaly-modal__title">Unfortunately, bots use DuckDuckGo too.</div>
<form class="challenge-form"></form></body></html>"""

_RSS_PAGE = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>Bing: openai pricing</title>
  <item>
    <title>OpenAI API Pricing</title>
    <link>https://openai.com/api/pricing/</link>
    <description>Current &lt;b&gt;API pricing&lt;/b&gt; and details.</description>
  </item>
  <item>
    <title>Pricing guide</title>
    <link>https://example.com/pricing</link>
    <description>A practical guide.</description>
  </item>
</channel></rss>"""


def _blocks(out: str) -> list[str]:
    """One entry per result, without the line that says how many there are. Splitting on a bare
    `- ` would cut inside titles like "Pricing - OpenAI API", so anchor on the line start."""
    import re

    return re.split(r"^- ", out, flags=re.MULTILINE)[1:]


class _FakeResponse:
    def __init__(self, status: int, text: str) -> None:
        self.status_code = status
        self.text = text
        self.content = text.encode("utf-8")
        self.encoding = "utf-8"


def _never(*args, **kwargs):
    raise AssertionError("a test tried to use the network")


_EMPTY = _FakeResponse(200, "<html><body>No results.</body></html>")
_EMPTY_RSS = '<rss version="2.0"><channel><title>Bing: openai pricing</title></channel></rss>'


class _SearchCase(unittest.TestCase):
    """Answer both providers' requests here so tests never use the network."""

    def setUp(self) -> None:
        web._ddg_rests_until = 0.0
        self.answer_with(_never)

    def tearDown(self) -> None:
        web._ddg_rests_until = 0.0
        mock.patch.stopall()

    def answer_with(self, answer) -> None:
        """Have every request answered by `answer(method, url, **what it was sent with)`."""
        mock.patch.stopall()
        mock.patch.object(
            requests.Session, "request", lambda session, *args, **kw: answer(*args, **kw)
        ).start()
        mock.patch.object(web, "_find", lambda host: ["93.184.216.34"]).start()

    def run_search(
        self,
        response: _FakeResponse,
        *,
        fallback: _FakeResponse | None = None,
        **args,
    ) -> str:
        seen: dict = {"asked": []}

        def answer(method, url, **kw):
            seen["asked"].append(url)
            if method == "POST":
                seen["url"] = url
                seen.update(kw)
                return response
            seen["fallback_url"] = url
            seen["fallback"] = kw
            return fallback or _FakeResponse(200, _RSS_PAGE)

        self.answer_with(answer)
        out = t_web_search({"query": "openai pricing", **args}, ToolContext(root=Path(".")))
        self.seen = seen
        return out


class TestTheRequestItself(_SearchCase):
    def test_it_posts_to_the_endpoint_that_is_not_challenge_gated(self) -> None:
        """The whole bug: GET on duckduckgo.com/html/ returns the 202 page."""
        self.run_search(_FakeResponse(200, _RESULTS_PAGE))
        self.assertEqual(self.seen["url"], "https://html.duckduckgo.com/html/")
        self.assertEqual(self.seen["data"], {"q": "openai pricing"})

    def test_it_sends_a_referer(self) -> None:
        self.run_search(_FakeResponse(200, _RESULTS_PAGE))
        self.assertIn("duckduckgo.com", self.seen["headers"]["Referer"])

    def test_insecure_ssl_still_reaches_verify(self) -> None:
        seen: dict = {}
        self.answer_with(
            lambda method, url, **kw: (seen.update(kw), _FakeResponse(200, _RESULTS_PAGE))[1]
        )
        ctx = ToolContext(root=Path("."))
        ctx.insecure_ssl = True
        t_web_search({"query": "x"}, ctx)
        self.assertFalse(seen["verify"])

    def test_a_whole_paragraph_is_cut_to_a_search(self) -> None:
        """DuckDuckGo turns searches of 500 characters away."""
        self.run_search(_FakeResponse(200, _RESULTS_PAGE), query="openai pricing " * 60)
        sent = self.seen["data"]["q"]
        self.assertLessEqual(len(sent), 400)
        self.assertTrue(sent.endswith(("openai", "pricing")), sent[-20:])

    def test_a_bang_does_not_send_the_search_elsewhere(self) -> None:
        self.run_search(_FakeResponse(200, _RESULTS_PAGE), query="!g openai pricing!")
        self.assertEqual(self.seen["data"]["q"], "g openai pricing!")

    def test_a_limit_that_is_no_number_does_not_stop_the_search(self) -> None:
        for limit in (None, "ten", "", [3]):
            out = self.run_search(_FakeResponse(200, _RESULTS_PAGE), limit=limit)
            self.assertEqual(len(_blocks(out)), 3, limit)


class TestParsing(_SearchCase):
    def test_results_are_listed_with_urls(self) -> None:
        out = self.run_search(_FakeResponse(200, _RESULTS_PAGE))
        self.assertIn("Pricing - OpenAI API", out)
        self.assertIn("https://developers.openai.com/api/docs/pricing", out)

    def test_entities_are_decoded(self) -> None:
        """`&#x27;` used to reach the model, which quoted it back verbatim."""
        out = self.run_search(_FakeResponse(200, _RESULTS_PAGE))
        self.assertIn("Python's asyncio", out)
        self.assertNotIn("&#x27;", out)

    def test_each_result_gets_its_own_snippet(self) -> None:
        """Pairing is positional, so an off-by-one would attach result 2's
        snippet to result 1."""
        blocks = _blocks(self.run_search(_FakeResponse(200, _RESULTS_PAGE)))
        self.assertIn("Latest pricing for the API.", blocks[0])
        self.assertNotIn("A tour of async/await.", blocks[0])
        self.assertIn("A tour of async/await.", blocks[1])

    def test_limit_is_honoured(self) -> None:
        out = self.run_search(_FakeResponse(200, _RESULTS_PAGE), limit=2)
        self.assertEqual(len(_blocks(out)), 2)

    def test_a_snippet_shipped_as_a_div_still_parses(self) -> None:
        """DDG has shipped it as both <a> and <div>; losing every snippet on
        their next markup change would be a silent regression."""
        page = _RESULTS_PAGE.replace('<a class="result__snippet"', '<div class="result__snippet"')
        page = page.replace("</a>\n    </div>", "</div>\n    </div>")
        self.assertIn("Latest pricing", self.run_search(_FakeResponse(200, page)))

    def test_the_first_line_says_how_much_was_found(self) -> None:
        """It is what the person sees in the row. It was "- " and the title of the first hit."""
        out = self.run_search(_FakeResponse(200, _RESULTS_PAGE))
        self.assertEqual(out.splitlines()[0], "3 results from DuckDuckGo")

    def test_advertisements_and_repeats_are_left_out(self) -> None:
        """Five of ten results could be advertisements, and the model recommended them."""
        ads = _RESULT.format(
            url="https://duckduckgo.com/y.js?ad_domain=shop.example&amp;ad_provider=bing",
            title="Buy pricing now",
            display="shop.example",
            snippet="Sale!",
        ) + _RESULT.format(
            url="//duckduckgo.com/l/?uddg=https%3A%2F%2Fshop.example%2F",
            title="Pricing deals",
            display="shop.example",
            snippet="Sale!",
        ).replace("web-result", "result--ad")
        again = _RESULT.format(
            url="https://example.com/third", title="Third again", display="", snippet="Again."
        )
        page = _RESULTS_PAGE.replace("<body>", "<body>" + ads).replace("</body>", again + "</body>")
        out = self.run_search(_FakeResponse(200, page))
        self.assertEqual(len(_blocks(out)), 3)
        self.assertNotIn("shop.example", out)
        self.assertNotIn("Third again", out)

    def test_an_address_comes_the_way_it_can_be_opened(self) -> None:
        """`&amp;` in an address was handed on, and the page then answered with an error."""
        href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fx%3D1%26y%3D2&amp;rut=abc"
        page = _RESULT.format(url=href, title="A page", display="", snippet="")
        self.assertIn(
            "  https://example.com/a?x=1&y=2\n", self.run_search(_FakeResponse(200, page)) + "\n"
        )

    def test_the_day_of_a_result_is_told(self) -> None:
        dated = "<span>&nbsp; &nbsp; 2026-08-01T00:00:00.0000000</span></div>"
        page = _RESULTS_PAGE.replace("</div>\n      </div>", dated + "\n      </div>", 1)
        blocks = _blocks(self.run_search(_FakeResponse(200, page)))
        self.assertIn("2026-08-01: Latest pricing for the API.", blocks[0])
        self.assertNotIn("2026-08-01", blocks[1])

    def test_a_result_with_no_snippet_still_appears(self) -> None:
        page = _RESULTS_PAGE.replace('class="result__snippet"', 'class="other"')
        out = self.run_search(_FakeResponse(200, page))
        self.assertIn("Pricing - OpenAI API", out)
        self.assertFalse(out.startswith("ERROR:"))


class TestRedirectUnwrapping(unittest.TestCase):
    def test_a_wrapped_link_becomes_its_destination(self) -> None:
        """The model is handed these to fetch; the redirector is useless to it."""
        self.assertEqual(
            web._unwrap("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&rut=abc"),
            "https://example.com/a",
        )

    def test_a_direct_link_is_untouched(self) -> None:
        self.assertEqual(web._unwrap("https://example.com/a"), "https://example.com/a")

    def test_a_wrapper_with_no_target_falls_back_to_the_original(self) -> None:
        href = "//duckduckgo.com/l/?rut=abc"
        self.assertEqual(web._unwrap(href), href)


class TestFailureModesAreDistinguished(_SearchCase):
    """Provider failures fall through without hiding total search failure."""

    def test_the_202_interstitial_falls_back_to_structured_results(self) -> None:
        out = self.run_search(_FakeResponse(202, _CHALLENGE_PAGE))
        self.assertFalse(out.startswith("ERROR:"))
        self.assertIn("OpenAI API Pricing", out)
        self.assertEqual(self.seen["fallback_url"], "https://www.bing.com/search")
        self.assertEqual(self.seen["fallback"]["params"]["format"], "rss")

    def test_fallback_rss_is_cleaned_and_includes_snippets(self) -> None:
        out = self.run_search(_FakeResponse(202, _CHALLENGE_PAGE))
        self.assertIn("https://openai.com/api/pricing/", out)
        self.assertIn("Current API pricing and details.", out)
        self.assertNotIn("<b>", out)

    def test_a_challenge_served_with_200_still_uses_the_fallback(self) -> None:
        self.assertIn("OpenAI API Pricing", self.run_search(_FakeResponse(200, _CHALLENGE_PAGE)))

    def test_a_primary_server_error_also_uses_the_fallback(self) -> None:
        out = self.run_search(_FakeResponse(503, "<html>Service Unavailable</html>"))
        self.assertIn("OpenAI API Pricing", out)

    def test_both_provider_failures_are_reported_together(self) -> None:
        out = self.run_search(
            _FakeResponse(202, _CHALLENGE_PAGE),
            fallback=_FakeResponse(503, "Service unavailable"),
        )
        # The person reads the first line, in the row, and the model the rest.
        first, rest = out.split("\n", 1)
        self.assertEqual(
            first,
            "ERROR: the web search isn't working right now. It usually does again after a few "
            "minutes.",
        )
        self.assertIn("DuckDuckGo takes this app for a robot, and Bing turned the search", rest)
        self.assertIn("Do not immediately retry", rest)

    def test_without_internet_it_says_so(self) -> None:
        """ "could not resolve html.duckduckgo.com — check the address or your DNS.; could not
        resolve www.bing.com…" is what stood in the row, and then in the answer."""

        def nowhere(host):
            raise web._Unfound(host, offline=True)

        self.answer_with(_never)
        with (
            mock.patch.object(web, "_find", nowhere),
            mock.patch.object(web, "_reach", lambda url: web._find(url)),
        ):
            out = t_web_search({"query": "x"}, ToolContext(root=Path(".")))
        first, rest = out.split("\n", 1)
        self.assertEqual(
            first, "ERROR: this computer seems to be offline, so nothing was looked up."
        )
        self.assertIn("Tell the person", rest)

    def test_an_engine_that_the_network_hides_does_not_end_the_search(self) -> None:
        """Some filters know no DuckDuckGo. That isn't the same as being offline."""

        def hidden(url):
            if "duckduckgo" in url:
                raise web._Unfound(url, offline=False)

        self.answer_with(lambda method, url, **kw: _FakeResponse(200, _RSS_PAGE))
        with mock.patch.object(web, "_reach", hidden):
            out = t_web_search({"query": "openai pricing"}, ToolContext(root=Path(".")))
        self.assertIn("OpenAI API Pricing", out)

    def test_the_model_is_told_not_to_make_the_answer_up(self) -> None:
        """Nothing told the person, and a small model answered as if it had looked."""
        out = self.run_search(
            _FakeResponse(202, _CHALLENGE_PAGE), fallback=_FakeResponse(503, "Service unavailable")
        )
        self.assertIn("tell the person", out)

    def test_a_genuinely_empty_search_is_not_an_error(self) -> None:
        out = self.run_search(_EMPTY, fallback=_FakeResponse(200, _EMPTY_RSS))
        self.assertTrue(out.startswith("(no results for openai pricing"), out)

    def test_what_one_engine_does_not_find_the_other_is_asked(self) -> None:
        self.assertIn("OpenAI API Pricing", self.run_search(_EMPTY))

    def test_a_page_that_changed_is_not_an_empty_search(self) -> None:
        """With other class names every search would have come back as "(no results)"."""
        page = _RESULTS_PAGE.replace("result__a", "hit-link").replace("result__", "hit__")
        out = self.run_search(_FakeResponse(200, page), fallback=_FakeResponse(200, _EMPTY_RSS))
        self.assertIn("no results", out)
        out = self.run_search(_FakeResponse(200, page), fallback=_FakeResponse(503, ""))
        self.assertTrue(out.startswith("ERROR:"), out)
        self.assertIn("has changed", out)

    def test_quotes_around_the_whole_question_are_dropped_when_nothing_matches(self) -> None:
        """A small model quotes its question, and no page has those very words in that order."""

        def answer(method, url, **kw):
            query = (kw.get("data") or kw.get("params"))["q"]
            if '"' in query:
                return _EMPTY if method == "POST" else _FakeResponse(200, _EMPTY_RSS)
            return _FakeResponse(200, _RESULTS_PAGE)

        self.answer_with(answer)
        out = t_web_search({"query": '"what is the openai pricing"'}, ToolContext(root=Path(".")))
        self.assertIn("Pricing - OpenAI API", out)
        self.assertIn("without the quotes", out)

    def test_a_page_about_anything_is_not_an_answer(self) -> None:
        """Bing gives programs it doesn't like results for another search altogether."""
        blocked = _FakeResponse(202, _CHALLENGE_PAGE)
        out = self.run_search(blocked, query="lion statue Lindau harbour")
        self.assertTrue(out.startswith("ERROR:"), out)
        self.assertIn("something else", out)
        # Not a word in common is one thing, another form of the word is not.
        web._ddg_rests_until = 0.0
        self.assertIn("OpenAI API", self.run_search(blocked, query="priced models"))
        # Languages written without spaces have no words to compare.
        web._ddg_rests_until = 0.0
        self.assertIn("OpenAI API", self.run_search(blocked, query="人工智能价格是多少"))

    def test_an_engine_that_takes_us_for_a_bot_is_left_alone_for_a_while(self) -> None:
        """Each search waited for its refusal first, and asking on keeps the block alive."""
        blocked = _FakeResponse(202, _CHALLENGE_PAGE)
        self.run_search(blocked)
        self.assertEqual(len(self.seen["asked"]), 2)
        self.assertIn("OpenAI API Pricing", self.run_search(blocked))
        self.assertEqual(self.seen["asked"], ["https://www.bing.com/search"])

    def test_results_are_returned_even_if_the_status_is_odd(self) -> None:
        """Parsing succeeded, so the status code is not worth failing over."""
        out = self.run_search(_FakeResponse(202, _RESULTS_PAGE))
        self.assertIn("Pricing - OpenAI API", out)
        self.assertFalse(out.startswith("ERROR:"))

    def test_a_transport_failure_is_described_not_dumped(self) -> None:
        """The urllib3/SSL traceback leaking into the transcript is the bug the
        error-surface work fixed; keep this path routed through it."""

        def boom(*a, **k):
            raise requests.exceptions.SSLError("CERTIFICATE_VERIFY_FAILED")

        self.answer_with(boom)
        out = t_web_search({"query": "x"}, ToolContext(root=Path(".")))
        self.assertTrue(out.startswith("ERROR:"))
        self.assertNotIn("Traceback", out)
        self.assertIn("certificate", out.lower())


class TestClean(unittest.TestCase):
    def test_tags_are_stripped_and_whitespace_collapsed(self) -> None:
        """The markup's own newlines would otherwise break the one-line-per-
        field layout the model reads."""
        self.assertEqual(web._clean("<b>Latest</b>\n   pricing\n  here"), "Latest pricing here")

    def test_entities_are_decoded(self) -> None:
        self.assertEqual(web._clean("A &amp; B &#x27;C&#x27;"), "A & B 'C'")


if __name__ == "__main__":
    unittest.main()
