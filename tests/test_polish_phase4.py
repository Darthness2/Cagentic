"""Phase 4b/4c regressions — context pressure and expanding truncated output.

The status bar showed a bare `context ~12,345`: a number with no denominator,
which said nothing about how close auto-compact was, so compaction arrived as a
surprise mid-task. And `_truncate` cut long tool output with no way to see the
rest — the model and the user both got the clipped text, but only the model was
supposed to.
"""

from __future__ import annotations

import contextlib
import io
import unittest

from cagentic import ui


def _segment(ctx: int, limit: int, compact_at: int) -> str:
    bar = ui.StatusBar(ctx_tokens=ctx, ctx_limit=limit, compact_at=compact_at)
    return ui._strip_ansi(bar._context_segment(ctx))


class TestContextPressure(unittest.TestCase):
    W = 200_000
    C = 120_000  # 60% of the window — engine.compact_threshold()

    def test_an_unknown_window_falls_back_to_the_absolute_count(self) -> None:
        """A percentage of an unknown total would be a fabricated number."""
        self.assertEqual(_segment(12_345, 0, 0), "context ~12,345")

    def test_a_known_window_reports_a_percentage(self) -> None:
        self.assertEqual(_segment(40_000, self.W, self.C), "context 20%")

    def test_a_fresh_session_does_not_mention_compaction(self) -> None:
        """Early on the trigger is irrelevant; showing it is just noise."""
        self.assertNotIn("compact", _segment(5_000, self.W, self.C))

    def test_the_trigger_appears_as_it_gets_close(self) -> None:
        self.assertEqual(_segment(100_000, self.W, self.C), "context 50% · compact at 60%")

    def test_crossing_the_threshold_says_so(self) -> None:
        self.assertIn("compacting", _segment(125_000, self.W, self.C))

    def test_a_near_miss_does_not_print_the_same_number_twice(self) -> None:
        """59.5% rounds to 60% against a 60% trigger — "60% · compact at 60%"
        reads like a stuck bar rather than a near miss."""
        seg = _segment(119_000, self.W, self.C)
        self.assertEqual(seg, "context 60% · compact soon")

    def test_the_threshold_is_relative_to_the_window_not_hardcoded(self) -> None:
        """An 8k local model and a 200k cloud model must both read sensibly —
        this is the Phase-1b budget showing through."""
        self.assertEqual(_segment(4_096, 8192, 4915), "context 50% · compact at 60%")

    def test_a_zero_compact_threshold_still_shows_the_percentage(self) -> None:
        self.assertEqual(_segment(50_000, self.W, 0), "context 25%")

    def test_over_full_context_does_not_crash(self) -> None:
        self.assertIn("compacting", _segment(500_000, self.W, self.C))


class TestStatusBarWiring(unittest.TestCase):
    def test_the_bar_defaults_to_no_budget(self) -> None:
        """Every other construction site (tests, sub-agents) must keep working
        without passing the new arguments."""
        bar = ui.StatusBar()
        self.assertEqual(bar._ctx_limit, 0)
        self.assertEqual(bar._compact_at, 0)

    def test_negative_inputs_are_clamped(self) -> None:
        bar = ui.StatusBar(ctx_limit=-5, compact_at=-9)
        self.assertEqual((bar._ctx_limit, bar._compact_at), (0, 0))

    def test_the_turn_feeds_the_live_budget_in(self) -> None:
        """Read per turn, not once — `/model` moves the window mid-session."""
        import inspect

        from cagentic.agent import Agent

        source = inspect.getsource(Agent.turn)
        self.assertIn("ctx_limit=self.engine.context_window()", source)
        self.assertIn("compact_at=self.engine.compact_threshold()", source)

    def test_the_reservation_is_untouched_by_the_new_arguments(self) -> None:
        """The Windows invisible-reply bug came from a reservation mismatch;
        adding constructor arguments must not disturb it."""
        self.assertEqual(ui.StatusBar(ctx_limit=1000)._reserve, 1)
        self.assertEqual(ui.StatusBar(extra_reserved_rows=1, ctx_limit=1000)._reserve, 2)


class TestExpandTruncatedOutput(unittest.TestCase):
    def setUp(self) -> None:
        from cagentic.tools import _last_truncated

        _last_truncated.clear()

    def test_nothing_truncated_means_nothing_to_expand(self) -> None:
        from cagentic.tools import last_truncated

        self.assertIsNone(last_truncated())

    def test_short_output_is_not_captured(self) -> None:
        from cagentic.tools import _truncate, last_truncated

        self.assertEqual(_truncate("hi", 100), "hi")
        self.assertIsNone(last_truncated())

    def test_the_full_text_survives_head_truncation(self) -> None:
        from cagentic.tools import _truncate, last_truncated

        original = "".join(f"line {i}\n" for i in range(2000))
        clipped = _truncate(original, 200)
        self.assertLess(len(clipped), len(original))
        self.assertEqual(last_truncated()["text"], original)

    def test_the_full_text_survives_middle_truncation(self) -> None:
        """`_truncate_ends` drops the middle, which is exactly the part Ctrl-O
        exists to recover."""
        from cagentic.tools import _truncate_ends, last_truncated

        original = "HEAD" + "m" * 5000 + "TAIL"
        _truncate_ends(original, 200)
        self.assertEqual(last_truncated()["text"], original)

    def _tool_line(self, result: str) -> str:
        from cagentic.agent import _RenderState, render_event
        from cagentic.engine import Message

        state, out = _RenderState(), io.StringIO()
        shown = {"name": "run_bash", "summary": "npm run build"}
        done = {**shown, "result": result, "first_line": result.splitlines()[0], "ok": True}
        with contextlib.redirect_stdout(out):
            render_event(Message("tool_call", shown), state)
            render_event(Message("tool_result", done), state)
        return ui._strip_ansi(out.getvalue())

    def test_the_line_of_a_cut_result_tells_the_user_the_key(self) -> None:
        """An invisible feature is not a feature.

        The key used to stand in the result itself, which the terminal doesn't print: the model
        was told to press Ctrl-O and the person never was.
        """
        from cagentic.tools import _truncate, _truncate_ends

        output = "> build\n" + "x" * 5000
        for cut in (_truncate(output, 100), _truncate_ends(output, 100)):
            self.assertNotIn("Ctrl-O", cut)
            self.assertIn("Ctrl-O", self._tool_line(cut))
        self.assertNotIn("Ctrl-O", self._tool_line("> build\nok"))

    def test_only_the_most_recent_is_kept(self) -> None:
        """Holding every truncated result would grow without bound."""
        from cagentic.tools import _truncate, last_truncated

        _truncate("a" * 3000, 100)
        _truncate("b" * 4000, 100)
        record = last_truncated()
        self.assertEqual(record["total"], 4000)
        self.assertTrue(record["text"].startswith("b"))

    def test_an_enormous_result_is_capped_and_says_so(self) -> None:
        from cagentic import tools as tools_mod

        huge = "z" * (tools_mod._EXPAND_CAP + 5000)
        tools_mod._truncate(huge, 100)
        record = tools_mod.last_truncated()
        self.assertTrue(record["clipped"])
        self.assertEqual(len(record["text"]), tools_mod._EXPAND_CAP)
        self.assertEqual(record["total"], len(huge))

    def test_the_returned_record_is_a_copy(self) -> None:
        """A caller mutating it must not corrupt the stored capture."""
        from cagentic.tools import _truncate, last_truncated

        _truncate("q" * 3000, 100)
        first = last_truncated()
        first["text"] = "tampered"
        self.assertNotEqual(last_truncated()["text"], "tampered")

    def test_the_key_shows_all_of_the_last_results(self) -> None:
        """What a command had printed was not to be seen anywhere, as nothing had been cut."""
        from cagentic import agent
        from cagentic.prompt import show_step_result
        from cagentic.tools import _truncate_ends

        def pressed() -> str:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                show_step_result()
            return ui._strip_ansi(out.getvalue())

        agent.step_results.clear()
        self.assertIn("nothing to show yet", pressed())
        self._tool_line("PASS (exit code 0)\n--- stdout ---\n" + "\n".join("abcdefgh"))
        long = "FAIL (exit code 1)\n--- output ---\n" + "\n".join(f"line {i}" for i in range(9999))
        self._tool_line(_truncate_ends(long, 500))
        self.assertIn("line 5000\n", pressed())
        shown = pressed()
        self.assertIn("a\nb\nc\nd\ne\nf\ng\nh\n", shown)
        self.assertNotIn("exit code", shown)  # that is for the model
        self.assertIn("line 5000\n", pressed())  # and from the start again


if __name__ == "__main__":
    unittest.main()
