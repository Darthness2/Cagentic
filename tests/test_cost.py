"""Phase 4a regressions — token spend and cost reporting.

`engine._usage` tracked tokens from the start but nothing surfaced it: no
`/cost`, no per-turn line, and — once Phase 1a added prompt caching — no way to
tell whether the caching was doing anything.

Two bugs fell out of building it. `_usage` accumulates for the whole *session*,
so the "tokens N in" footer was a running total that read like a per-turn cost
(on both the terminal and the web UI). And an unpriced model needs to report
*nothing* rather than $0.00 — a fabricated zero is worse than an honest gap.
"""

from __future__ import annotations

import unittest

from cagentic.fmt import fmt_cost, fmt_reply_line, fmt_tokens
from cagentic.providers import (
    CACHE_READ_RATE,
    CACHE_WRITE_RATE,
    cost_without_cache,
    estimate_cost,
    price_for,
)

# Anthropic's published rate for this model, in USD per million tokens.
_OPUS = "anthropic:claude-opus-5"
_OPUS_IN, _OPUS_OUT = 5.00, 25.00


class TestPriceTable(unittest.TestCase):
    def test_known_models_resolve(self) -> None:
        self.assertEqual(price_for(_OPUS, {}), (_OPUS_IN, _OPUS_OUT))
        self.assertEqual(price_for("anthropic:claude-opus-5-6", {}), (4.00, 20.00))
        self.assertEqual(price_for("anthropic:claude-sonnet-5-6", {}), (2.00, 10.00))
        self.assertEqual(price_for("anthropic:claude-haiku-4-5", {}), (1.00, 5.00))
        self.assertEqual(price_for("openai:gpt-6.2-sol", {}), (2.00, 10.00))

    def test_a_dated_name_is_the_same_model(self) -> None:
        self.assertEqual(price_for("anthropic:claude-haiku-4-5-20251001", {}), (1.00, 5.00))
        self.assertEqual(price_for("openai:gpt-5.4-2026-03-05", {}), (2.50, 15.00))

    def test_a_model_is_not_priced_as_the_one_its_name_begins_with(self) -> None:
        """Opus 5.6 cost what Opus 5 did, a quarter too much, and GPT-5.4 Pro would have been
        shown at a twelfth of what it costs."""
        for newer in ("anthropic:claude-opus-5-9", "openai:gpt-5.4-pro", "openai:gpt-6.2"):
            self.assertIsNone(price_for(newer, {}), newer)

    def test_another_services_model_is_not_priced_as_openais(self) -> None:
        """LM Studio and LocalAI can call a model on this computer "gpt-4o"."""
        for address, price in (
            ("http://localhost:1234/v1", (0.0, 0.0)),
            ("https://openrouter.ai/api/v1", None),
        ):
            cfg = {"providers": {"openai": {"base_url": address}}}
            self.assertEqual(price_for("openai:gpt-4o", cfg), price, address)

    def test_local_models_are_explicitly_free(self) -> None:
        """Zero, not None — `/cost` should say $0.00 for a local model rather
        than 'unknown rate'."""
        self.assertEqual(price_for("ollama:qwen2.5:7b", {}), (0.0, 0.0))
        self.assertEqual(price_for("llama3:8b", {}), (0.0, 0.0))

    def test_an_unlisted_cloud_model_has_no_price(self) -> None:
        """A confidently wrong price is worse than no price."""
        self.assertIsNone(price_for("openai:some-future-model", {}))

    def test_blank_specs_do_not_crash(self) -> None:
        for spec in ("", "   ", None):
            self.assertIsNone(price_for(spec, {}))  # type: ignore[arg-type]


class TestPricingOverride(unittest.TestCase):
    def _cfg(self, value) -> dict:
        return {"models": {"openai:gpt-4o": {"pricing": value}}}

    def test_a_list_override_is_honoured(self) -> None:
        self.assertEqual(price_for("openai:gpt-4o", self._cfg([2.5, 10.0])), (2.5, 10.0))

    def test_a_comma_string_is_honoured(self) -> None:
        """`/set` writes a string; rejecting it would silently ignore a rate
        the user believes they configured."""
        self.assertEqual(price_for("openai:gpt-4o", self._cfg("2.50,10.00")), (2.5, 10.0))

    def test_a_space_separated_string_is_honoured(self) -> None:
        self.assertEqual(price_for("openai:gpt-4o", self._cfg("2.50 10.00")), (2.5, 10.0))

    def test_garbage_falls_back_instead_of_crashing(self) -> None:
        for bad in ("abc", "1,2,3", [], {"in": 1}, 5):
            self.assertEqual(price_for("openai:gpt-4o", self._cfg(bad)), (2.5, 10.0), bad)

    def test_negative_rates_are_rejected(self) -> None:
        self.assertEqual(price_for("openai:gpt-4o", self._cfg("-1,10")), (2.5, 10.0))

    def test_an_override_beats_the_table(self) -> None:
        cfg = {"models": {_OPUS: {"pricing": "1,2"}}}
        self.assertEqual(price_for(_OPUS, cfg), (1.0, 2.0))


class TestCostMath(unittest.TestCase):
    def test_plain_input_and_output(self) -> None:
        usage = {"input": 1_000_000, "output": 1_000_000}
        self.assertAlmostEqual(estimate_cost(usage, _OPUS, {}), _OPUS_IN + _OPUS_OUT)

    def test_cache_reads_bill_at_a_fraction_of_input(self) -> None:
        usage = {"input": 0, "output": 0, "cache_read": 1_000_000}
        self.assertAlmostEqual(estimate_cost(usage, _OPUS, {}), _OPUS_IN * CACHE_READ_RATE)

    def test_cache_writes_carry_a_premium(self) -> None:
        usage = {"input": 0, "output": 0, "cache_write": 1_000_000}
        self.assertAlmostEqual(estimate_cost(usage, _OPUS, {}), _OPUS_IN * CACHE_WRITE_RATE)

    def test_cached_tokens_are_not_double_counted_as_input(self) -> None:
        """Providers report `input` as the *uncached remainder*; adding the
        cached tokens back in would inflate every cached turn."""
        cached = {"input": 100, "output": 0, "cache_read": 1_000_000}
        plain = {"input": 100, "output": 0}
        delta = estimate_cost(cached, _OPUS, {}) - estimate_cost(plain, _OPUS, {})
        self.assertAlmostEqual(delta, _OPUS_IN * CACHE_READ_RATE)

    def test_caching_actually_saves_money(self) -> None:
        """The whole point of Phase 1a — if this ever inverts, caching is
        costing the user money."""
        usage = {"input": 2_000, "output": 800, "cache_read": 40_000, "cache_write": 12_000}
        with_cache = estimate_cost(usage, _OPUS, {})
        without = cost_without_cache(usage, _OPUS, {})
        self.assertLess(with_cache, without)

    def test_the_counterfactual_prices_every_token_at_full_rate(self) -> None:
        usage = {"input": 1_000, "output": 0, "cache_read": 2_000, "cache_write": 3_000}
        self.assertAlmostEqual(cost_without_cache(usage, _OPUS, {}), 6_000 * _OPUS_IN / 1e6)

    def test_a_newer_model_reads_its_cache_for_less(self) -> None:
        """A twentieth of the input rate. It was a tenth for all of them until Opus 5.5."""
        usage = {"cache_read": 1_000_000}
        self.assertAlmostEqual(estimate_cost(usage, "anthropic:claude-opus-5-6", {}), 0.20)

    def test_a_long_request_costs_what_it_does(self) -> None:
        """Every part of it, and what comes out of the cache counts towards its length."""
        for model, most, rates in (
            ("openai:gpt-6.2-sol", 272_000, (0.20, 15.00)),
            ("anthropic:claude-haiku-5-5", 100_000, (0.05, 2.50)),
        ):
            short = {"cache_read": most, "output": 1_000_000}
            long = {**short, "cache_read": most + 1}
            self.assertLess(estimate_cost(short, model, {}), estimate_cost(long, model, {}) * 0.7)
            read, written = rates
            self.assertAlmostEqual(
                estimate_cost(long, model, {}), (most + 1) * read / 1e6 + written, 6
            )

    def test_what_the_service_says_it_charged_is_believed(self) -> None:
        usage = {"input": 1_000, "output": 10, "charged": 0.0123}
        self.assertEqual(estimate_cost(usage, "openai:moonshotai/kimi-k3", {}), 0.0123)

    def test_a_local_model_costs_nothing(self) -> None:
        usage = {"input": 500_000, "output": 500_000}
        self.assertEqual(estimate_cost(usage, "ollama:qwen2.5:7b", {}), 0.0)

    def test_an_unpriced_model_returns_none_not_zero(self) -> None:
        """None means 'unknown'; 0.0 would render as a free turn."""
        usage = {"input": 500_000, "output": 500_000}
        self.assertIsNone(estimate_cost(usage, "openai:unknown-model", {}))
        self.assertIsNone(cost_without_cache(usage, "openai:unknown-model", {}))

    def test_missing_and_none_fields_are_treated_as_zero(self) -> None:
        self.assertEqual(estimate_cost({}, _OPUS, {}), 0.0)
        self.assertEqual(estimate_cost({"input": None, "output": None}, _OPUS, {}), 0.0)


class TestPerTurnDelta(unittest.TestCase):
    """`_usage` is a session running total, so a per-turn figure has to be a
    delta — otherwise the footer grows every turn while reading per-turn."""

    def _engine(self):
        import tempfile
        from pathlib import Path

        from cagentic.agent import Agent

        self._tmp = tempfile.TemporaryDirectory()
        self._cfg = tempfile.TemporaryDirectory()
        import os

        os.environ["XDG_CONFIG_HOME"] = self._cfg.name

        class _NullClient:
            pass

        return Agent(_NullClient(), "test-model", Path(self._tmp.name)).engine

    def tearDown(self) -> None:
        for name in ("_tmp", "_cfg"):
            d = getattr(self, name, None)
            if d is not None:
                try:
                    d.cleanup()
                except (OSError, PermissionError):
                    pass

    def test_the_delta_excludes_earlier_turns(self) -> None:
        eng = self._engine()
        eng._usage.update({"input": 1000, "output": 200})
        eng._usage_at_turn_start = dict(eng._usage)  # turn boundary
        eng._usage.update({"input": 1300, "output": 260})
        self.assertEqual(eng.turn_usage()["input"], 300)
        self.assertEqual(eng.turn_usage()["output"], 60)

    def test_the_first_turn_reports_its_own_spend(self) -> None:
        eng = self._engine()
        eng._usage.update({"input": 900, "output": 120})
        self.assertEqual(eng.turn_usage()["input"], 900)

    def test_a_turn_with_no_calls_is_all_zeroes(self) -> None:
        eng = self._engine()
        eng._usage.update({"input": 500})
        eng._usage_at_turn_start = dict(eng._usage)
        self.assertTrue(all(v == 0 for v in eng.turn_usage().values()))

    def test_cost_report_marks_an_unpriced_cloud_model(self) -> None:
        eng = self._engine()
        eng.state.update(active_model_spec="openai:some-future-model")
        eng._count({"input": 1000, "output": 100})
        report = eng.cost_report()
        self.assertIsNone(report["spent"])
        self.assertIsNone(report["saved"])

    def test_a_bare_model_name_is_an_ollama_tag_and_therefore_free(self) -> None:
        """`providers.parse_model` treats anything without a known provider
        prefix as a local Ollama tag, so it prices at zero rather than unknown."""
        eng = self._engine()
        eng._count({"input": 1000, "output": 100})
        self.assertEqual(eng.cost_report()["spent"], 0.0)

    def test_cost_report_prices_a_known_model(self) -> None:
        eng = self._engine()
        eng.state.update(active_model_spec=_OPUS)
        eng._count({"input": 1_000_000, "output": 0, "cache_read": 1_000_000})
        report = eng.cost_report()
        self.assertAlmostEqual(report["spent"], _OPUS_IN + _OPUS_IN * CACHE_READ_RATE)
        self.assertGreater(report["saved"], 0)

    def test_each_request_is_priced_as_the_model_that_was_asked(self) -> None:
        """A chat begun on this computer and continued with Claude was billed as Claude's from
        the first word: 2 million free tokens became ten dollars."""
        eng = self._engine()
        eng._count({"input": 2_000_000})
        eng.state.update(active_model_spec=_OPUS)
        eng._usage_at_turn_start, eng._bill_at_turn_start = dict(eng._usage), dict(eng._bill)
        eng._count({"input": 100_000})
        self.assertAlmostEqual(eng.cost_report()["spent"], 0.5)
        self.assertAlmostEqual(eng.cost_report(turn=True)["spent"], 0.5)
        eng.state.update(active_model_spec="ollama:qwen3:8b")
        self.assertAlmostEqual(eng.cost_report()["spent"], 0.5)

    def test_what_is_known_is_said_beside_what_is_not(self) -> None:
        eng = self._engine()
        eng.state.update(active_model_spec=_OPUS)
        eng._count({"input": 100_000})
        eng.state.update(active_model_spec="openai:some-future-model")
        eng._count({"input": 100_000})
        report = eng.cost_report()
        self.assertAlmostEqual(report["spent"], 0.5)
        self.assertTrue(report["unpriced"])


class TestFormatting(unittest.TestCase):
    def test_token_magnitudes(self) -> None:
        self.assertEqual(fmt_tokens(340), "340")
        self.assertEqual(fmt_tokens(1200), "1.2k")
        self.assertEqual(fmt_tokens(2000), "2k")
        self.assertEqual(fmt_tokens(1_500_000), "1.5M")

    def test_sub_cent_costs_stay_visible(self) -> None:
        """Cached traffic makes these the common case; '$0.00' would hide the
        entire point of the caching work."""
        self.assertEqual(fmt_cost(0.0011), "$0.0011")
        self.assertEqual(fmt_cost(0.0), "$0.00")
        self.assertEqual(fmt_cost(1.5), "$1.50")

    def test_no_cost_renders_as_empty(self) -> None:
        self.assertEqual(fmt_cost(None), "")

    def test_the_line_under_a_reply_says_what_the_app_says(self) -> None:
        """The terminal had "↑1.2k ↓340 · 11.1k cached · $0.00 · 4s", the app speed and time."""
        line = fmt_reply_line(
            {
                "input": 1200,
                "output": 340,
                "cache_read": 11_100,
                "write_ms": 10_000,
                "load_ms": 60_000,
                "seconds": 72.4,
                "cost": {"spent": 0.0113, "saved": 0.031},
            }
        )
        self.assertEqual(line, "34 tokens/s · 1m 12s · $0.01 (saved $0.03)")

    def test_a_slow_model_keeps_a_decimal(self) -> None:
        line = fmt_reply_line({"output": 45, "write_ms": 10_000, "seconds": 60})
        self.assertEqual(line, "4.5 tokens/s · 1m")

    def test_a_reply_that_cost_nothing_shows_no_money(self) -> None:
        """ "$0.00" stood under every reply of a model on this computer."""
        for cost in ({"spent": 0.0}, {"spent": None}, None):
            self.assertNotIn("$", fmt_reply_line({"seconds": 3, "cost": cost}))

    def test_a_trivial_saving_is_not_advertised(self) -> None:
        """Rounding noise presented as a saving reads as spin."""
        self.assertEqual(fmt_reply_line({"cost": {"spent": 0.02, "saved": 0.0001}}), "$0.02")

    def test_a_short_quick_reply_has_no_line(self) -> None:
        self.assertEqual(fmt_reply_line({"output": 3, "write_ms": 90, "seconds": 0.4}), "")
        self.assertEqual(fmt_reply_line({}), "")


class TestSurfacesAreWired(unittest.TestCase):
    def test_the_done_event_carries_the_per_turn_delta_and_cost(self) -> None:
        import inspect

        from cagentic import engine as engine_mod

        # The whole class, not submit_message: the done events are built in
        # whichever internal method the turn loop currently lives in, and
        # this check is about the payload, not about where it is assembled.
        source = inspect.getsource(engine_mod.QueryEngine)
        self.assertIn('"turn_usage"', source)
        self.assertIn('"cost"', source)

    def test_the_terminal_shows_the_reply_and_not_the_whole_session(self) -> None:
        import contextlib
        import io

        from cagentic.agent import _RenderState, render_event
        from cagentic.engine import Message

        done = {
            "usage": {"input": 90_000, "output": 9_000, "write_ms": 900_000},
            "stats": {"output": 100, "write_ms": 2_000, "seconds": 3.2, "cost": {"spent": 0.0}},
        }
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            render_event(Message("done", done), _RenderState())
        self.assertEqual(shown.getvalue(), "  · 50 tokens/s · 3s\n")

    def test_the_web_ui_prefers_the_delta_too(self) -> None:
        """Both front ends had the same session-total bug; fixing one would
        leave the other quietly wrong."""
        from pathlib import Path

        js = (
            Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets" / "app.js"
        ).read_text(encoding="utf-8")
        # The line under a reply is drawn from that reply's own numbers.
        self.assertIn("statsRow(d.stats||{...(d.turn_usage||{}),cost:d.cost})", js)
        self.assertNotIn("d.usage", js)

    def test_cost_is_registered_in_the_command_catalog(self) -> None:
        from cagentic.prompt import COMMAND_GROUPS

        names = {name for _s, entries in COMMAND_GROUPS for name, _a, _h in entries}
        self.assertIn("/cost", names)


if __name__ == "__main__":
    unittest.main()
