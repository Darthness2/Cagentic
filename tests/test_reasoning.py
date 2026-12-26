"""Phase 4d regressions — sampling parameters and reasoning display.

Two live bugs, both found while investigating "should users see the model's
thinking":

1. Cagentic sets `temperature` on every request (QueryEngine defaults it to
   0.4) and `_build_body` forwarded it unconditionally. Anthropic REMOVED the
   sampling parameters on Opus 4.7/4.8/5, Sonnet 5, Fable 5 and Mythos 5 —
   sending `temperature` there is a 400, so those models could not be used at
   all. Every turn failed before it started.
2. The engine has emitted a `thinking` event since day one and the terminal has
   rendered it as dim italic — but the gateway never mapped it, and `app.js`
   never stripped `<think>` tags, so on the web a local reasoning model's
   markup was escaped and rendered into the answer body.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from cagentic.anthropic_client import AnthropicClient, _accepts_sampling_params

_APP_JS = Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets" / "app.js"


class TestSamplingParamGate(unittest.TestCase):
    """Anthropic removed temperature/top_p/top_k on the newer families."""

    def test_models_that_reject_sampling_params(self) -> None:
        for name in (
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-sonnet-5",
            "claude-fable-5",
            "claude-mythos-5",
        ):
            self.assertFalse(_accepts_sampling_params(name), name)

    def test_models_that_still_accept_them(self) -> None:
        for name in (
            "claude-opus-4-6",
            "claude-opus-4-5",
            "claude-sonnet-4-6",
            "claude-haiku-4-5",
            "claude-3-5-sonnet-20241022",
        ):
            self.assertTrue(_accepts_sampling_params(name), name)

    def test_a_provider_prefix_is_tolerated(self) -> None:
        self.assertFalse(_accepts_sampling_params("anthropic:claude-opus-5"))
        self.assertTrue(_accepts_sampling_params("anthropic:claude-opus-4-6"))

    def test_an_unknown_model_is_assumed_to_reject(self) -> None:
        """The two mistakes aren't symmetric: omitting the parameter costs a
        default sampling setting, sending it to a model that rejects it costs
        the whole request. So an unrecognised (likely newer) model gets none."""
        self.assertFalse(_accepts_sampling_params("claude-something-new"))
        self.assertFalse(_accepts_sampling_params(""))


class TestRequestBody(unittest.TestCase):
    def _client(self) -> AnthropicClient:
        return AnthropicClient(api_key="test-key")

    def _body(self, model: str) -> dict:
        return self._client()._build_body(
            model,
            [{"role": "user", "content": "hi"}],
            None,
            {"temperature": 0.4},
            stream=False,
        )

    def test_temperature_is_withheld_from_current_models(self) -> None:
        """The whole bug: this is what 400s on every single turn."""
        for name in ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-8"):
            self.assertNotIn("temperature", self._body(name), name)

    def test_temperature_still_reaches_older_models(self) -> None:
        body = self._body("claude-opus-4-6")
        self.assertEqual(body["temperature"], 0.4)

    def test_the_rest_of_the_body_is_unaffected(self) -> None:
        body = self._body("claude-opus-5")
        self.assertEqual(body["model"], "claude-opus-5")
        self.assertTrue(body["messages"])
        self.assertIn("max_tokens", body)

    def test_no_temperature_option_is_still_fine(self) -> None:
        body = self._client()._build_body(
            "claude-opus-4-6", [{"role": "user", "content": "hi"}], None, {}, stream=False
        )
        self.assertNotIn("temperature", body)


class TestWebUIReasoning(unittest.TestCase):
    """The terminal has rendered reasoning since day one; the browser showed raw markup.

    What the page does with it is tested in a real browser (tests/e2e); this only pins what a
    browser test can't see."""

    def setUp(self) -> None:
        self.js = _APP_JS.read_text(encoding="utf-8")

    def test_the_page_never_looks_for_reasoning_in_the_answer(self) -> None:
        """Two readers of the same tags is how they came to disagree. The gateway sends reasoning
        apart from the answer, so markup in an answer is the answer."""
        self.assertNotIn("think(?:ing)?>", self.js)

    def test_reasoning_is_drawn_by_the_renderer_that_escapes(self) -> None:
        """Model output is untrusted. That an <img> in it stays text is shown by the case "thinks"
        in tests/e2e/test_transcript.py."""
        self.assertIn("mdBlocks(completeStreamingMarkdown(box._said,done),!done)", self.js)

    def test_the_reasoning_block_has_styling(self) -> None:
        css = (_APP_JS.parent / "app.css").read_text(encoding="utf-8")
        self.assertIn(".think-box", css)
        self.assertIn(".think-body", css)


class TestTerminalReasoning(unittest.TestCase):
    def _draw(self, *events) -> str:
        """What the terminal shows, colours aside: "·" is reasoning, "●" the reply."""
        import io
        from contextlib import redirect_stdout

        from cagentic import agent, ui
        from cagentic.engine import Message

        out = io.StringIO()
        state = agent._RenderState()
        write = ui.sync_write
        ui.sync_write = out.write
        try:
            with redirect_stdout(out):
                for kind, data in events:
                    agent.render_event(Message(kind, data), state)
        finally:
            ui.sync_write = write
        return ui.sanitize(out.getvalue())

    def test_reasoning_and_answer_are_drawn_apart(self) -> None:
        shown = self._draw(
            ("thinking", {"text": "Let me ", "delta": True}),
            ("thinking", {"text": "see.\nYes.", "delta": True}),
            ("delta", {"text": "It is "}),
            ("delta", {"text": "4."}),
            ("assistant", {"text": "It is 4."}),
        )
        lines = [line.rstrip() for line in shown.splitlines() if line.strip()]
        self.assertEqual(lines, ["  · Let me see.", "    Yes.", "  ● It is 4."])

    def test_a_reply_that_only_thought_does_not_hide_the_answer_that_follows(self) -> None:
        shown = self._draw(
            ("thinking", {"text": "hm", "delta": True}),
            ("assistant", {"text": "It is 4."}),
        )
        self.assertIn("It is 4.", shown)

    def test_plan_blocks_are_elided(self) -> None:
        """Plans render as their own panel; showing both would duplicate."""
        shown = self._draw(("delta", {"text": "Sure.\n<plan>\n1. look\n</plan>\nGo"}), ("done", {}))
        self.assertNotIn("look", shown)
        self.assertIn("Go", shown)


if __name__ == "__main__":
    unittest.main()
