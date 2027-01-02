"""Regressions for two things that leaked implementation detail at the user.

1. Resizing the terminal mid-turn sprayed duplicated "working …" status lines
   into the scrollback: a window drag emits a continuous stream of sizes, and
   the bar re-reserved its row (a destructive, scrolling operation) on every
   one of them.

2. A failed `web_fetch` printed sixty lines of urllib3 traceback into the
   middle of the assistant's reply. Nothing configured a logging handler, so
   Python's lastResort handler sent every `exc_info=True` record to stderr.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest
import requests
from cloud_services import CloudServices


class TestRequestErrorMessages(unittest.TestCase):
    """The model reads these strings and decides what to do next, so they have
    to name the cause and the fix — not restate the stack."""

    def setUp(self) -> None:
        import requests

        from cagentic.web import describe_request_error

        self.requests = requests
        self.describe = describe_request_error

    def test_ssl_error_names_the_cause_and_the_switch(self) -> None:
        exc = self.requests.exceptions.SSLError(
            "HTTPSConnectionPool(host='openai.com', port=443): Max retries exceeded "
            "(Caused by SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED] "
            "certificate verify failed: self-signed certificate in certificate chain')))"
        )
        out = self.describe(exc, "https://openai.com/pricing")
        self.assertEqual(len(out.splitlines()), 1, "must be one line, not a traceback")
        self.assertIn("openai.com", out)
        self.assertIn("intercepting HTTPS", out)
        self.assertIn("insecure_ssl", out)
        # Steer the model away from a pointless retry loop.
        self.assertIn("Do NOT retry", out)
        for noise in ("Traceback", "urllib3", "_ssl.c", 'File "'):
            self.assertNotIn(noise, out)

    def test_insecure_ssl_is_a_real_settable_key(self) -> None:
        """The SSL message tells the user to run `/set insecure_ssl true`; if
        that key ever stops being valid the advice becomes a lie."""
        from cagentic.command_utils import _BOOLEAN_SETTINGS, validate_config_value

        self.assertIn("insecure_ssl", _BOOLEAN_SETTINGS)
        self.assertIsNone(validate_config_value("insecure_ssl", True))

    def test_each_failure_mode_gets_its_own_sentence(self) -> None:
        cases = [
            (self.requests.exceptions.ConnectTimeout("x"), "doesn't answer"),
            (self.requests.exceptions.ReadTimeout("x"), "took too long to answer"),
            (self.requests.exceptions.TooManyRedirects("x"), "too many redirects"),
            (self.requests.exceptions.ProxyError("x"), "the proxy"),
            (
                self.requests.exceptions.ConnectionError("Connection refused"),
                "refused the connection",
            ),
            (
                self.requests.exceptions.ConnectionError("Name or service not known"),
                "Is this computer online?",
            ),
            (self.requests.exceptions.ConnectionError("No route to host"), "It may be down"),
        ]
        for exc, expected in cases:
            out = self.describe(exc, "https://example.test/a")
            self.assertIn(expected, out, type(exc).__name__)
            self.assertEqual(len(out.splitlines()), 1, type(exc).__name__)

    def test_a_refused_connection_is_known_in_every_language(self) -> None:
        # Windows says it in its own, so there it was "may be down, or this computer is offline".
        said = "Hedef makine etkin olarak reddettiğinden bağlantı kurulamadı"
        with mock.patch("socket.socket.connect", side_effect=ConnectionRefusedError(10061, said)):
            with self.assertRaises(self.requests.exceptions.ConnectionError) as caught:
                self.requests.get("http://127.0.0.1:9/a", timeout=5)
        out = self.describe(caught.exception, "http://127.0.0.1:9/a")
        self.assertEqual(out, "ERROR: 127.0.0.1 refused the connection.")

    def test_unknown_error_is_still_one_bounded_line(self) -> None:
        exc = self.requests.exceptions.RequestException("boom\n" + "x" * 5000)
        out = self.describe(exc, "https://example.test/a")
        self.assertEqual(len(out.splitlines()), 1)
        self.assertLess(len(out), 400)


class TestLoggingStaysOffTheTranscript(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        import os

        os.environ["XDG_CONFIG_HOME"] = self._tmp.name
        # Reset the module's one-shot guard so setup() runs against the temp dir.
        from cagentic import logs

        logs._CONFIGURED = False
        self.logs = logs
        self.logger = logging.getLogger("cagentic")
        self._old_handlers = list(self.logger.handlers)
        self.logger.handlers.clear()

    def tearDown(self) -> None:
        self.logger.handlers.clear()
        self.logger.handlers.extend(self._old_handlers)
        self.logs._CONFIGURED = False
        try:
            self._tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_a_traceback_goes_to_the_file_and_not_to_stderr(self) -> None:
        self.logs.setup(debug=False)
        captured = io.StringIO()
        old, sys.stderr = sys.stderr, captured
        try:
            try:
                raise ValueError("something went wrong deep in a library")
            except ValueError:
                logging.getLogger("cagentic.tools").warning("fetch failed", exc_info=True)
        finally:
            sys.stderr = old

        self.assertEqual(captured.getvalue(), "", "diagnostics must not reach the transcript")
        text = Path(self.logs.log_path()).read_text(encoding="utf-8")
        self.assertIn("something went wrong", text)
        self.assertIn("Traceback", text)

    def test_a_full_log_that_another_program_has_open_goes_on(self) -> None:
        """Windows doesn't rename such a file. With the app beside the clock, every warning in a
        terminal was a traceback in the chat from the day the log was full."""
        log = self.logs.log_path()
        log.parent.mkdir(parents=True)
        log.write_text("x" * (self.logs.MAX_BYTES - 5) + "\n", encoding="utf-8")
        older = log.with_name("cagentic.log.1")
        older.write_text("older", encoding="utf-8")
        self.logs.setup(debug=False)
        captured = io.StringIO()
        with (
            mock.patch.object(sys, "stderr", captured),
            mock.patch("os.replace", side_effect=PermissionError(32, "in use")),
            mock.patch("os.rename", side_effect=PermissionError(32, "in use")),
        ):
            for n in range(5):
                logging.getLogger("cagentic.tools").warning("held %s", n)
        self.assertEqual(captured.getvalue(), "")
        self.assertIn("held 4", log.read_text(encoding="utf-8"))
        self.assertEqual(older.read_text(encoding="utf-8"), "older")
        self.assertTrue(all(h.stream is None for h in self.logger.handlers), "nobody holds it")
        logging.getLogger("cagentic.tools").warning("free again")
        self.assertIn("held 4", older.read_text(encoding="utf-8"))
        self.assertEqual(log.with_name("cagentic.log.2").read_text(encoding="utf-8"), "older")
        self.assertLess(log.stat().st_size, 200)

    def test_propagation_is_off_so_lastresort_never_fires(self) -> None:
        """lastResort is what wrote to stderr; it only runs when a record
        reaches the root logger with no handlers anywhere."""
        self.logs.setup(debug=False)
        self.assertFalse(self.logger.propagate)
        self.assertTrue(self.logger.handlers)

    def test_debug_mirrors_to_stderr(self) -> None:
        self.logs.setup(debug=True)
        kinds = {type(h).__name__ for h in self.logger.handlers}
        self.assertIn("StreamHandler", kinds)
        self.assertEqual(self.logger.level, logging.DEBUG)


class TestStatusBarResize(unittest.TestCase):
    """The bar must not touch the scroll region until the size settles."""

    def _bar(self, rows: int):
        from cagentic import ui

        bar = ui.StatusBar(ctx_tokens=10)
        bar._active = True
        bar._last_rows = rows
        bar._pending_rows = rows
        return bar

    def _paint_to(self, bar, rows: int, at: float) -> str:
        """Run one _paint() with a stubbed terminal size and clock."""
        import shutil

        from cagentic import ui

        out = io.StringIO()
        old_size, old_stdout, old_time = shutil.get_terminal_size, sys.stdout, ui.time.monotonic
        shutil.get_terminal_size = lambda fallback=(80, 24): type(
            "S", (), {"lines": rows, "columns": 80}
        )()
        sys.stdout = out
        ui.time.monotonic = lambda: at
        try:
            bar._paint()
        finally:
            shutil.get_terminal_size = old_size
            sys.stdout = old_stdout
            ui.time.monotonic = old_time
        return out.getvalue()

    def test_steady_size_paints_without_touching_the_region(self) -> None:
        bar = self._bar(24)
        out = self._paint_to(bar, 24, 100.0)
        self.assertNotIn("\033[1;", out, "no DECSTBM on an unchanged size")
        self.assertIn("\033[24;1H", out, "still paints the bar row")

    def test_first_sight_of_a_new_size_paints_nothing(self) -> None:
        """Painting against a geometry we're about to redo is what stranded
        stale 'working …' lines in the scrollback."""
        bar = self._bar(24)
        self.assertEqual(self._paint_to(bar, 30, 100.0), "")

    def test_a_drag_does_not_re_reserve_on_every_tick(self) -> None:
        from cagentic import ui

        bar = self._bar(24)
        emitted = [
            self._paint_to(bar, rows, 100.0 + i * 0.05)
            for i, rows in enumerate([30, 31, 32, 33, 34, 35])
        ]
        self.assertEqual([o for o in emitted if o], [], "a drag must produce no output at all")
        # Once it holds still past the settle window, exactly one re-reserve.
        settled = self._paint_to(bar, 35, 100.0 + ui._RESIZE_SETTLE + 1.0)
        self.assertEqual(settled.count("\033[1;34r"), 1)
        self.assertEqual(bar._last_rows, 35)

    def test_growing_clears_the_old_bar_row(self) -> None:
        """It's now mid-screen holding stale text; leaving it there is the
        duplicated-line symptom."""
        from cagentic import ui

        bar = self._bar(24)
        self._paint_to(bar, 40, 100.0)
        out = self._paint_to(bar, 40, 100.0 + ui._RESIZE_SETTLE + 1.0)
        self.assertIn("\033[24;1H\033[2K", out, "old row must be cleared")

    def test_shrinking_does_not_address_a_row_that_no_longer_exists(self) -> None:
        from cagentic import ui

        bar = self._bar(40)
        self._paint_to(bar, 24, 100.0)
        out = self._paint_to(bar, 24, 100.0 + ui._RESIZE_SETTLE + 1.0)
        self.assertNotIn("\033[40;1H", out)


if __name__ == "__main__":
    unittest.main()


class TestOllamaLoadFailure(unittest.TestCase):
    """Dec 2026, a Mac: a Hugging Face qwen35 GGUF that Ollama's llama.cpp can't
    read. The chat showed only "could not be completed"; the reason has to name
    the cause and the way out, not read as an out-of-memory."""

    def test_a_model_that_wont_load_says_so(self) -> None:
        from cagentic.ollama_client import _explain_http_error

        body = (
            '{"error":"llama-server process has terminated: exit status 1: error loading '
            'model: done_getting_tensors: wrong number of tensors; expected 858, got 851"}'
        )
        text = _explain_http_error(500, body)
        self.assertIn("couldn't load this model", text)
        self.assertIn("Update Ollama", text)
        self.assertNotIn("out of memory", text)

    def test_a_load_ollama_gives_up_itself(self) -> None:
        # Real words of 0.40.25, after five minutes in which the load got nowhere. They were shown
        # as they are, "timed out waiting for llama-server to start -" and all.
        from cagentic.ollama_client import _explain_http_error

        for body in ("llama-server to start - ", "llama runner to start - progress 0.42 - "):
            text = _explain_http_error(500, f'{{"error":"timed out waiting for {body}"}}')
            self.assertIn("gave up loading this model", text)
            self.assertNotIn("timed out", text)
        short = (
            "timed out waiting for llama-server to start - ggml_aligned_malloc: insufficient memory"
        )
        self.assertIn("ran out of memory", _explain_http_error(500, f'{{"error":"{short}"}}'))
        busy = '{"error":"server busy, please try again.  maximum pending requests exceeded"}'
        self.assertIn("too many requests waiting", _explain_http_error(503, busy))

    def test_an_ollama_that_lost_its_runner_says_how_to_get_it_back(self) -> None:
        # Real words of 0.40.25 with that one file gone, as a virus scanner leaves it.
        from cagentic.ollama_client import _explain_http_error

        body = (
            '{"error":"error starting llama-server: llama-server binary not found (checked: '
            'C:\\\\Users\\\\Ann\\\\AppData\\\\Local\\\\Programs\\\\Ollama\\\\llama-server.exe)"}'
        )
        text = _explain_http_error(500, body)
        self.assertIn("install it over this one", text)
        self.assertNotIn("another model", text)
        self.assertNotIn("llama-server", text)

    def test_the_chat_keeps_the_reason_after_restoring(self) -> None:
        js = (
            Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets" / "app.js"
        ).read_text(encoding="utf-8")
        # Saved with the reply and drawn when the chat is, notes and ending both: a failed reply is
        # no longer drawn again with the reason beside it.
        self.assertIn("addEnding(m.ending);", js)
        self.assertIn("(m.notes||[]).forEach(addTurnNote);", js)


GLIMMER_BODY = (
    '{"error":"llama-server process has terminated: exit status 1: error: load_hparams: '
    "unknown projector type: muse-glimmer-1.5\\nerror: load_hparams: unknown projector "
    'type: muse-glimmer-1.5"}'
)


class TestModelNewerThanOllama(unittest.TestCase):
    """Mete, Windows, Dec 2026: a day-old Hugging Face model downloaded fine, then the
    chat said "streaming connection broke (chat HTTP 500: …unknown projector type…);
    retrying without streaming" and retried a load that could only fail again."""

    def test_an_unknown_projector_is_named_with_the_way_out(self) -> None:
        from cagentic.ollama_client import _explain_http_error

        text = _explain_http_error(500, GLIMMER_BODY)
        self.assertIn("can't run this model yet", text)
        self.assertIn("muse-glimmer-1.5", text)
        self.assertIn("Update Ollama", text)

    def test_a_load_failure_is_its_own_error(self) -> None:
        from cagentic.ollama_client import ModelLoadError, _http_error

        self.assertIsInstance(_http_error(500, GLIMMER_BODY), ModelLoadError)
        self.assertNotIsInstance(_http_error(500, "xml syntax error"), ModelLoadError)

    def test_the_engine_does_not_retry_a_model_that_cannot_load(self) -> None:
        import tempfile

        from cagentic.engine import QueryEngine
        from cagentic.ollama_client import ModelLoadError, _explain_http_error
        from cagentic.state import AppState

        class Client:
            nonstream_calls = 0

            def chat_stream_assembled(self, **_kw):
                raise ModelLoadError(_explain_http_error(500, GLIMMER_BODY))
                yield  # pragma: no cover - makes this a generator

            def chat(self, **_kw):
                Client.nonstream_calls += 1
                raise AssertionError("the non-streaming retry ran")

        # SQLite holds its file open on Windows, so the cleanup must tolerate it.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            old = os.environ.get("XDG_CONFIG_HOME")
            os.environ["XDG_CONFIG_HOME"] = tmp
            try:
                ws = Path(tmp) / "ws"
                ws.mkdir()
                state = AppState(workspace=ws, home=Path(tmp), tools_enabled=False)
                engine = QueryEngine(Client(), state, "m", stream=True)
                engine.learning = False
                events = list(engine.submit_message("hey"))
            finally:
                if old is None:
                    os.environ.pop("XDG_CONFIG_HOME", None)
                else:
                    os.environ["XDG_CONFIG_HOME"] = old
        kinds = [(e.kind, (e.data or {}).get("text", "")) for e in events]
        self.assertEqual(Client.nonstream_calls, 0)
        self.assertFalse(any("retrying without streaming" in t for _, t in kinds))
        self.assertTrue(any(k == "error" and "can't run this model yet" in t for k, t in kinds))


CUDA_CRASH_BODY = json.dumps(
    {
        "error": "an error was encountered while running the model: CUDA error\n"
        "CUDA error: an illegal memory access was encountered"
    }
)


class TestToolResultsNameTheirTool(unittest.TestCase):
    """Mete, Windows, Dec 2026, Muse-Glimmer-1.5-30B: every chat died right after its
    first tool call with "non-streaming retry also failed". Ollama reads the tool's
    name from `tool_name`; Cagentic sent only `name`, which Ollama drops, and that
    model's template refuses a tool result with no name."""

    HISTORY = [
        {"role": "user", "content": "look around"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "list_dir", "arguments": {}}}],
        },
        {"role": "tool", "name": "list_dir", "content": "37 entries"},
    ]

    def _post(self, url, json=None, **kwargs):  # noqa: A002 - requests' own argument name
        """Ollama with a strict template: it knows only the fields its API documents."""
        import json as js

        nameless = any(m["role"] == "tool" and not m.get("tool_name") for m in json["messages"])
        reply = {"message": {"role": "assistant", "content": "Done"}, "done": True}

        class Resp:
            status_code = 500 if nameless else 200
            text = '{"error":"Jinja Exception: tool message has no name"}'

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def json(self):
                return reply

            def iter_lines(self, decode_unicode=True):
                return iter([js.dumps(reply)])

        return Resp()

    def test_both_request_paths_send_the_name_ollama_reads(self) -> None:
        import copy
        from unittest import mock

        from cagentic.ollama_client import OllamaClient

        history = copy.deepcopy(self.HISTORY)
        client = OllamaClient("http://127.0.0.1:9")
        client._show = lambda model: {}
        with mock.patch("cagentic.ollama_client.requests.post", side_effect=self._post):
            self.assertEqual(client.chat("m", history)["content"], "Done")
            events = list(client.chat_stream_assembled("m", history))
        self.assertEqual(events[-1][1]["message"]["content"], "Done")
        # Added on the way out only: saved chats and the cloud providers keep their shape.
        self.assertEqual(history, self.HISTORY)


class TestModelCrashMidReply(unittest.TestCase):
    """Mete, Windows, Dec 2026, a 30B model with a 128K context: the chat showed
    "Streaming connection broke (chat HTTP 500: {"error":"…CUDA error: an illegal memory
    access was encountered"}); retrying without streaming", sat on "Thinking" for a
    minute while the retry crashed the same way, then ended on "non-streaming retry
    also failed" with no reason."""

    def test_a_cuda_crash_is_its_own_error_in_plain_words(self) -> None:
        from cagentic.ollama_client import ModelCrashError, ModelLoadError, _http_error

        err = _http_error(500, CUDA_CRASH_BODY, 131072)
        self.assertIsInstance(err, ModelCrashError)
        self.assertNotIsInstance(err, ModelLoadError)
        text = str(err)
        self.assertIn("crashed on your graphics card", text)
        self.assertIn("an illegal memory access was encountered", text)
        self.assertIn("128K", text)
        self.assertIn("Settings > Tuning", text)
        self.assertNotIn("/set", text)  # the terminal puts that in, see `ui._HERE`
        self.assertNotIn('{"error"', text)

    def test_a_small_context_does_not_blame_the_context(self) -> None:
        from cagentic.ollama_client import _http_error

        text = str(_http_error(500, CUDA_CRASH_BODY, 8192))
        self.assertNotIn("num_ctx", text)
        self.assertIn("smaller model", text)

    def test_other_errors_lose_the_json_wrapper(self) -> None:
        from cagentic.ollama_client import ModelCrashError, _http_error

        err = _http_error(500, '{"error":"something odd"}')
        self.assertNotIsInstance(err, ModelCrashError)
        self.assertIn("(something odd)", str(err))
        self.assertNotIn("{", str(err))
        self.assertNotIn("HTTP", str(err))

    def test_boom_is_not_out_of_memory(self) -> None:
        from cagentic.ollama_client import _explain_http_error

        self.assertNotIn("out of memory", _explain_http_error(500, '{"error":"boom"}'))
        self.assertIn("out of memory", _explain_http_error(500, "CUDA OOM while allocating"))

    def test_an_error_line_inside_a_stream_raises(self) -> None:
        from unittest import mock

        from cagentic.ollama_client import ModelCrashError, OllamaClient

        lines = [
            json.dumps({"message": {"role": "assistant", "content": "Sure"}, "done": False}),
            CUDA_CRASH_BODY,
        ]

        class Resp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_lines(self, decode_unicode=True):
                yield from lines

        client = OllamaClient(num_ctx=131072)
        client._show = lambda model: {}
        with mock.patch("cagentic.ollama_client.requests.post", return_value=Resp()):
            stream = client.chat_stream_assembled("m", [{"role": "user", "content": "hi"}])
            self.assertEqual(next(stream), ("delta", "Sure"))
            with self.assertRaises(ModelCrashError):
                next(stream)

    def _run(self, client) -> list[tuple[str, str]]:
        import tempfile

        from cagentic.engine import QueryEngine
        from cagentic.state import AppState

        # SQLite holds its file open on Windows, so the cleanup must tolerate it.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            old = os.environ.get("XDG_CONFIG_HOME")
            os.environ["XDG_CONFIG_HOME"] = tmp
            try:
                ws = Path(tmp) / "ws"
                ws.mkdir()
                state = AppState(workspace=ws, home=Path(tmp), tools_enabled=False)
                engine = QueryEngine(client, state, "m", stream=True)
                engine.learning = False
                events = list(engine.submit_message("look through my computer"))
            finally:
                if old is None:
                    os.environ.pop("XDG_CONFIG_HOME", None)
                else:
                    os.environ["XDG_CONFIG_HOME"] = old
        return [(e.kind, (e.data or {}).get("text", "")) for e in events]

    def test_the_engine_does_not_retry_a_crash(self) -> None:
        from cagentic.ollama_client import _http_error

        class Client:
            nonstream_calls = 0

            def chat_stream_assembled(self, **_kw):
                raise _http_error(500, CUDA_CRASH_BODY, 131072)
                yield  # pragma: no cover - makes this a generator

            def chat(self, **_kw):
                Client.nonstream_calls += 1
                raise AssertionError("the non-streaming retry ran")

        kinds = self._run(Client())
        self.assertEqual(Client.nonstream_calls, 0)
        self.assertFalse(any("without streaming" in t for _, t in kinds))
        self.assertTrue(
            any(k == "error" and "crashed on your graphics card" in t for k, t in kinds)
        )

    def test_a_failed_retry_says_why(self) -> None:
        from cagentic.ollama_client import OllamaError

        class Client:
            def chat_stream_assembled(self, **_kw):
                raise OllamaError("chat HTTP 500: first failure")
                yield  # pragma: no cover - makes this a generator

            def chat(self, **_kw):
                raise OllamaError("chat HTTP 502: bad gateway")

        kinds = self._run(Client())
        errors = [t for k, t in kinds if k == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("bad gateway", errors[0])
        self.assertNotIn("non-streaming retry also failed", errors[0])

    def test_a_retry_that_crashes_reads_as_one_sentence(self) -> None:
        from cagentic.ollama_client import OllamaError, _http_error

        class Client:
            def chat_stream_assembled(self, **_kw):
                raise OllamaError("chat HTTP 500: first failure")
                yield  # pragma: no cover - makes this a generator

            def chat(self, **_kw):
                raise _http_error(500, CUDA_CRASH_BODY, 8192)

        errors = [t for k, t in self._run(Client()) if k == "error"]
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith("The model crashed on your graphics card"))


# What each of these means to somebody who types it, or sets it as OLLAMA_HOST for `ollama serve`.
ADDRESSES = [
    ("", "http://localhost:11434"),
    ("localhost", "http://localhost:11434"),
    (' "http://localhost:11434/" ', "http://localhost:11434"),
    ("0.0.0.0:11434", "http://127.0.0.1:11434"),
    ("http://0.0.0.0:8080", "http://127.0.0.1:8080"),
    (":11434", "http://localhost:11434"),
    ("http://:8000", "http://localhost:8000"),
    ("::", "http://[::1]:11434"),
    ("::1", "http://[::1]:11434"),
    ("[::]:11434", "http://[::1]:11434"),
    ("fe80::1", "http://[fe80::1]:11434"),
    ("192.168.1.20", "http://192.168.1.20:11434"),
    ("http://192.168.1.20:8080/", "http://192.168.1.20:8080"),
    ("http:/localhost:11434", "http://localhost:11434"),
    ("http://", "http://localhost:11434"),
    # Ollama serves no https of its own, so what does is a proxy, on https's own port.
    ("https://ollama.example.com", "https://ollama.example.com"),
    ("https://ollama.example.com:8443", "https://ollama.example.com:8443"),
    ("https://example.com/ollama", "https://example.com/ollama"),
    # Copied from a page about its API, or from another program's settings.
    ("http://localhost:11434/api/tags", "http://localhost:11434"),
    ("http://localhost:11434/v1/", "http://localhost:11434"),
    ("https://example.com/ollama/api/", "https://example.com/ollama"),
    ("HTTP://LocalHost:11434", "http://localhost:11434"),
    ("http://me:secret@192.168.1.20", "http://me:secret@192.168.1.20:11434"),
]


@pytest.mark.parametrize(("typed", "address"), ADDRESSES)
def test_an_address_means_what_the_person_meant(typed, address):
    from cagentic.ollama_client import OllamaClient

    assert OllamaClient(typed).host == address


@pytest.mark.parametrize(
    "typed", ["localhost:99999", "localhost:abc", "my computer", "tcp://localhost", "C:\\Ollama"]
)
def test_an_address_nobody_can_use_does_not_keep_the_app_from_starting(typed, monkeypatch):
    # Saved by a version that checked too late, or set by hand: every client was refused, the
    # app ended before its window opened, and nothing in it could repair the setting.
    from cagentic.providers import build_client

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert build_client({"host": typed}).host == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_HOST", typed)
    assert build_client({}).host == "http://localhost:11434"


class _Answer:
    def __init__(self, status: int, body: str) -> None:
        self.status_code, self.text = status, body

    def json(self):
        import json as _json

        return _json.loads(self.text)


class _Reply:
    """A response the way requests hands one over: lines as bytes, and no charset."""

    encoding = None

    def __init__(self, lines=(), status=200, body="", breaks=None):
        self.lines, self.status_code, self.text, self.breaks = lines, status, body, breaks
        self.ok, self.headers = status < 400, {}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def close(self):
        return None

    def iter_lines(self, **_kwargs):
        yield from self.lines
        if self.breaks:
            raise self.breaks

    def json(self):
        return json.loads(self.text)


@pytest.mark.parametrize(
    ("status", "body", "says"),
    [
        (200, "<html>Sign in</html>", "isn't Ollama"),
        (200, "[]", "isn't Ollama"),
        (200, '"hello"', "isn't Ollama"),
        (404, "404 page not found", "isn't Ollama"),
        (401, "", "isn't Ollama"),
        (500, '{"error":"open manifests: permission denied"}', "manifests: permission denied"),
        (502, "<html><h1>502 Bad Gateway</h1></html>", "isn't Ollama"),
    ],
)
def test_an_answer_that_is_not_a_list_of_models(status, body, says, monkeypatch):
    # Another program on Ollama's port, or a proxy's sign-in page. A list or a word instead of
    # an object ended in an AttributeError nobody expected.
    from cagentic.ollama_client import OllamaClient, OllamaError

    monkeypatch.setattr("requests.get", lambda *_a, **_k: _Answer(status, body))
    for ask in (OllamaClient().list_models, OllamaClient().list_models_detailed):
        with pytest.raises(OllamaError) as caught:
            ask()
        text = str(caught.value)
        assert says in text and "http://localhost:11434" in text
        assert not any(raw in text for raw in ("<h", "{", "HTTP", "Error", "for url"))


def test_no_models_and_nameless_ones_are_not_an_error(monkeypatch):
    from cagentic.ollama_client import OllamaClient

    for body, names in (
        ('{"models":null}', []),
        ('{"models":[]}', []),
        ('{"models":[{"size":1},{"name":"qwen3:8b"},null]}', ["qwen3:8b"]),
    ):
        monkeypatch.setattr("requests.get", lambda *_a, body=body, **_k: _Answer(200, body))
        assert OllamaClient().list_models() == names


def test_an_ollama_that_is_slow_is_not_called_off(monkeypatch):
    from cagentic.ollama_client import OllamaClient, OllamaError

    def slow(*_a, **_k):
        raise requests.ReadTimeout("read timed out")

    monkeypatch.setattr("requests.get", slow)
    with pytest.raises(OllamaError, match="taking too long to answer"):
        OllamaClient().list_models()


def test_a_delete_that_fails_is_not_told_as_a_failed_chat(monkeypatch):
    from cagentic.ollama_client import OllamaClient, OllamaError

    jammed = (
        "remove C:\\\\Users\\\\me\\\\.ollama\\\\models\\\\blobs\\\\sha256-ab: The process cannot access "
        "the file because it is being used by another process."
    )
    monkeypatch.setattr(
        "requests.delete", lambda *_a, **_k: _Answer(500, '{"error":"' + jammed + '"}')
    )
    with pytest.raises(OllamaError) as caught:
        OllamaClient().delete_model("qwen3:8b")
    text = str(caught.value)
    assert "Qwen3 8B" in text and "still in use" in text
    assert "HTTP" not in text and "sha256" not in text


@pytest.mark.parametrize(
    "refused, said",
    [
        (
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate",
            "This computer doesn't trust the certificate of Ollama at https://10.0.0.9:11434. An "
            "address with http:// needs none.",
        ),
        (
            "[SSL: WRONG_VERSION_NUMBER] wrong version number",
            "Ollama at https://10.0.0.9:11434 takes no secure connection. Its address has to start "
            "with http://.",
        ),
    ],
)
def test_an_address_with_https_that_is_refused_is_not_an_ollama_that_is_off(
    monkeypatch, refused, said
) -> None:
    """`requests` counts it as a connection that failed, so an Ollama that was running "isn't
    installed on this computer", and starting another one was tried."""
    from cagentic.desktop import ollama_state
    from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError

    def refuse(*args, **kwargs):
        raise requests.exceptions.SSLError(f"Max retries exceeded (Caused by SSLError({refused}))")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", refuse)
    client = OllamaClient("https://10.0.0.9:11434")
    message = [{"role": "user", "content": "hi"}]
    asked = [
        client.list_models_detailed,
        client.version,
        lambda: client.loaded_models(strict=True),
        lambda: client.load("qwen3:8b"),
        lambda: client.delete_model("qwen3:8b"),
        lambda: list(client.pull_stream("qwen3:8b")),
        lambda: list(client.chat_stream_assembled("qwen3:8b", message)),
    ]
    for ask in asked:
        with pytest.raises(OllamaError) as caught:
            ask()
        assert str(caught.value).startswith(said)
        assert not isinstance(caught.value, OllamaUnreachableError)
    assert str(caught.value).endswith("Check the address in Settings > Models.")  # for its button
    assert ollama_state(client) != "stopped"  # so nobody starts one, or sends for the installer


class TestWhatAFailedChatSays(unittest.TestCase):
    """Every failure is one or two sentences and names its kind, so a screen can offer the way
    out (`code`). It used to be the library's own words, or "nothing is listening" for a
    connection that broke halfway through a reply."""

    def _ollama(self, reply) -> Exception:
        import requests

        from cagentic.ollama_client import OllamaClient, OllamaError

        client = OllamaClient("http://127.0.0.1:11434")
        side = {"side_effect": reply} if isinstance(reply, Exception) else {"return_value": reply}
        with mock.patch.object(requests, "post", **side):
            with self.assertRaises(OllamaError) as caught:
                list(client.chat_stream_assembled("m", [{"role": "user", "content": "hi"}]))
        return caught.exception

    def _cloud(self, reply, base_url="https://openrouter.ai/api/v1") -> Exception:
        from cagentic.openai_client import OpenAIClient, OpenAIError

        client = OpenAIClient("key", base_url=base_url)
        side = {"side_effect": reply} if isinstance(reply, Exception) else {"return_value": reply}
        with mock.patch.object(client._session, "post", **side):
            with self.assertRaises(OpenAIError) as caught:
                list(client.chat_stream_assembled("gpt-4o", [{"role": "user", "content": "hi"}]))
        return caught.exception

    def test_a_crash_in_the_middle_of_a_reply_is_read_from_the_stream(self) -> None:
        # The line comes as bytes, and was searched as text: "TypeError: a bytes-like object
        # is required, not 'str'" is what the chat showed.
        err = self._ollama(
            _Reply(
                [
                    b'{"message":{"content":"Half an"}}',
                    b'{"error":"llama runner process has terminated: exit status 2"}',
                ]
            )
        )
        self.assertEqual(err.code, "crashed")
        self.assertNotIn("bytes-like", str(err))

    def test_a_connection_that_breaks_mid_reply_is_not_ollama_being_off(self) -> None:
        import requests

        broken = requests.exceptions.ChunkedEncodingError("Connection broken")
        err = self._ollama(_Reply([b'{"message":{"content":"Half an"}}'], breaks=broken))
        self.assertIn("lost in the middle of the reply", str(err))
        self.assertEqual(err.code, "other")

    def test_each_failure_has_its_own_code(self) -> None:
        import requests

        memory = (
            '{"error":"model requires more system memory (21.3 GiB) than is available (14.2 GiB)"}'
        )
        cases = [
            (requests.ConnectionError("refused"), "not_running", "Start Ollama"),
            (_Reply(status=404, body='{"error":"model \'m\' not found"}'), "not_installed", '"m"'),
            (_Reply(status=500, body=memory), "no_memory", "needs 21.3 GB and 14.2 GB is free"),
            (
                _Reply(status=500, body='{"error":"CUDA error: out of memory"}'),
                "no_memory",
                "memory",
            ),
            (_Reply(status=500, body="error loading model: bad magic"), "cant_run", "newer Ollama"),
        ]
        for reply, code, says in cases:
            err = self._ollama(reply)
            self.assertEqual((err.code, err.retry), (code, False), str(err))
            self.assertIn(says, str(err))

    def test_a_cloud_refusal_is_a_sentence_not_an_http_library_error(self) -> None:
        import requests

        cases = [
            (_Reply(status=401, body='{"error":{"message":"bad key"}}'), "refused the API key"),
            (_Reply(status=429, body='{"error":{"message":"slow down"}}'), "Wait a minute"),
            (_Reply(status=429, body='{"error":{"code":"insufficient_quota"}}'), "no credit left"),
            (_Reply(status=404, body="{}"), "Pick another model"),
            (requests.ConnectionError("dns"), "Check your internet connection"),
        ]
        for reply, says in cases:
            err = self._cloud(reply)
            self.assertIn(says, str(err))
            self.assertNotIn("http", str(err).lower())

    def test_an_error_line_in_a_cloud_stream_is_not_skipped(self) -> None:
        # The reply just stopped, as if the model had finished.
        err = self._cloud(
            _Reply(
                [
                    b'data: {"choices":[{"delta":{"content":"Half an"}}]}',
                    b'data: {"error":{"message":"overloaded","code":503}}',
                ]
            )
        )
        self.assertIn("too much to do", str(err))

    def test_credit_that_ends_during_a_reply_is_called_that(self) -> None:
        # "OpenAI has a problem on its side (You exceeded your current quota …). Try again in a
        # minute", and "refused the request" for a service that says 402. No minute helps there.
        said = [
            b'data: {"choices":[{"delta":{"content":"Half an"}}]}',
            b'data: {"error":{"message":"You exceeded your current quota, please check your plan",'
            b'"type":"insufficient_quota","code":"insufficient_quota"}}',
        ]
        refused = b'data: {"error":{"message":"Insufficient credits","code":402}}'
        for reply in (_Reply(said), _Reply([said[0], refused]), _Reply(status=402, body="{}")):
            err = self._cloud(reply)
            self.assertIn("no credit left", str(err))
            self.assertFalse(err.retry)
        slow = b'data: {"error":{"message":"Rate limit reached","code":"rate_limit_exceeded"}}'
        self.assertIn('Say "continue" in a minute', str(self._cloud(_Reply([said[0], slow]))))

    def test_a_program_in_the_house_that_is_off_is_not_the_internets_fault(self) -> None:
        # LM Studio on another computer: "Check your internet connection" in the chat, and in
        # Settings what helps.
        import requests

        from cagentic.openai_client import explain_no_answer

        off = requests.ConnectionError("refused")
        for at in ("localhost:1234", "192.168.1.20:1234", "pc:8000", "studio.local:1234"):
            said, _ = explain_no_answer(at, off, f"http://{at}/v1")
            self.assertIn("Start the program that runs there", said)
        for at, base in (("OpenAI", ""), ("router.example", "https://router.example/v1")):
            self.assertIn("Check your internet connection", explain_no_answer(at, off, base)[0])

    def test_a_cloud_reply_reports_its_tokens_and_why_it_ended(self) -> None:
        from cagentic.openai_client import OpenAIClient

        client = OpenAIClient("key", base_url="https://openrouter.ai/api/v1")
        lines = [
            b'data: {"choices":[{"delta":{"content":"Half an"}}]}',
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":2}}',
            b"data: [DONE]",
        ]
        with mock.patch.object(client._session, "post", return_value=_Reply(lines)):
            _kind, done = list(client.chat_stream_assembled("m", []))[-1]
        self.assertEqual((done["prompt_eval_count"], done["eval_count"]), (9, 2))
        self.assertEqual(done["stop_reason"], "length")

    def test_two_calls_that_share_an_index_stay_two_calls(self) -> None:
        from cagentic.openai_client import OpenAIClient

        def call(cid: str, path: str) -> bytes:
            fn = {"name": "read_file", "arguments": json.dumps({"path": path})}
            piece = {"tool_calls": [{"index": 0, "id": cid, "function": fn}]}
            return b"data: " + json.dumps({"choices": [{"delta": piece}]}).encode()

        client = OpenAIClient("key", base_url="https://openrouter.ai/api/v1")
        lines = [call("1", "a.txt"), call("2", "b.txt"), b"data: [DONE]"]
        with mock.patch.object(client._session, "post", return_value=_Reply(lines)):
            _kind, done = list(client.chat_stream_assembled("m", []))[-1]
        paths = [c["function"]["arguments"]["path"] for c in done["message"]["tool_calls"]]
        self.assertEqual(paths, ["a.txt", "b.txt"])


# -- what a cloud service answers, said so that a person knows what to do ------


def _claude_says(status: int, kind: str, message: str, code: str = "", **headers: str) -> list:
    from cloud_services import fail

    return [fail(status, kind, message, code, **headers)]


@pytest.mark.parametrize(
    ("reply", "says"),
    [
        (
            _claude_says(
                400,
                "invalid_request_error",
                "Your credit balance is too low to access the Anthropic API. Please go to Plans & "
                "Billing to upgrade or purchase credits.",
            ),
            "Your Anthropic account has no credit left. Add some on their website, or pick "
            "another model.",
        ),
        (
            _claude_says(
                400,
                "invalid_request_error",
                "You have reached your specified API usage limits. You will regain access on "
                "2027-01-01 at 00:00 UTC.",
            ),
            "Your Anthropic account has reached its spending limit, until 1 January 2027. Raise "
            "the limit on their website, or pick another model.",
        ),
        (
            _claude_says(429, "rate_limit_error", "Spend cap.", "enforced_spend_limit_reached"),
            "Your Anthropic account has reached its spending limit. Raise the limit on their "
            "website, or pick another model.",
        ),
        (
            _claude_says(403, "permission_error", "Your API key does not have permission."),
            'Anthropic doesn\'t let this key use "claude-opus-5-6" (Your API key does not have '
            "permission). Pick another model.",
        ),
        (
            _claude_says(500, "api_error", "Internal server error"),
            "Anthropic has a problem on its side (Internal server error). Try again in a minute.",
        ),
        (
            _claude_says(529, "overloaded_error", "Overloaded"),
            "Anthropic has too much to do right now. Try again in a minute.",
        ),
    ],
)
@pytest.mark.parametrize("streamed", [True, False])
def test_what_anthropic_refuses_is_a_sentence_with_a_next_step(reply, says, streamed, monkeypatch):
    # "Anthropic streaming error: 400 Client Error: Bad Request for url:
    # https://api.anthropic.com/v1/messages" was all there was for an account without credit.
    from cagentic import anthropic_client

    monkeypatch.setattr(anthropic_client, "_API_URL", "")  # put back afterwards
    asked = "claude-opus-5-6", [{"role": "user", "content": "Hello"}]
    with CloudServices() as cloud:
        client = cloud.anthropic()
        cloud.replies = [list(reply)]
        with pytest.raises(anthropic_client.AnthropicError) as caught:
            client.chat(*asked) if not streamed else list(client.chat_stream_assembled(*asked))
    assert str(caught.value) == says


def test_a_wrong_key_and_an_unknown_model_are_named(monkeypatch):
    from cagentic import anthropic_client

    monkeypatch.setattr(anthropic_client, "_API_URL", "")
    ask = [{"role": "user", "content": "Hello"}]
    with CloudServices() as cloud:
        client = cloud.anthropic()
        with pytest.raises(anthropic_client.AnthropicError, match='doesn.t offer "claude-9"'):
            client.chat("claude-9", ask)
        client._session.headers["x-api-key"] = "a-secret-key"
        with pytest.raises(anthropic_client.AnthropicError) as caught:
            client.chat("claude-opus-5-6", ask)
    assert str(caught.value) == "Anthropic refused the API key. Check it in Settings > Models."


def test_an_error_in_the_middle_of_anthropics_answer_is_not_skipped(monkeypatch):
    # The event was read past, so half an answer looked like all of it.
    from cloud_services import fail_in_stream, say

    from cagentic import anthropic_client

    monkeypatch.setattr(anthropic_client, "_API_URL", "")
    got = []
    with CloudServices() as cloud:
        client = cloud.anthropic()
        cloud.replies = [[say("Half an"), fail_in_stream("overloaded_error", "Overloaded")]]
        with pytest.raises(anthropic_client.AnthropicError, match="too much to do") as caught:
            for piece in client.chat_stream_assembled(
                "claude-opus-5-6", [{"role": "user", "content": "Hello"}]
            ):
                got.append(piece)
    assert "".join(text for kind, text in got if kind == "delta") == "Half an"
    assert caught.value.retry
    # "Try again" would throw the first half away.
    assert str(caught.value).endswith('Say "continue" in a minute to go on.')


@pytest.mark.parametrize(
    ("service", "status", "body", "says"),
    [
        ("OpenAI", 429, {"code": "credit_balance_exhausted"}, "no credit left"),
        ("OpenAI", 429, {"code": "project_spend_limit_exceeded"}, "spending limit"),
        ("OpenAI", 403, {"code": "unsupported_country_region_territory"}, "from where you are"),
        ("OpenAI", 503, {"code": "server_is_overloaded"}, "too much to do"),
        ("openrouter.ai", 402, {"message": "Insufficient credits"}, "no credit left"),
        ("api.deepseek.com", 402, {"message": "Insufficient Balance"}, "no credit left"),
        # A tool or a model with money in its name is not an empty account.
        ("OpenAI", 400, {"message": "Invalid schema for 'credit_card_check'"}, "credit_card_check"),
    ],
)
def test_money_places_and_busy_services_are_told_apart(service, status, body, says):
    from cagentic.openai_client import explain_refusal

    words, _again = explain_refusal(service, status, json.dumps({"error": body}), "gpt-9")
    assert says in words
    assert words.endswith((".", "?"))


def test_what_a_provider_behind_openrouter_said_is_what_is_shown():
    # "Provider returned error" says nothing; the reason is beside it.
    from cagentic.openai_client import explain_refusal

    inner = {"error": {"message": "messages[1].content must be a string"}}
    error = {"message": "Provider returned error", "code": 400}
    error["metadata"] = {"raw": json.dumps(inner), "provider_name": "Groq"}
    words, _again = explain_refusal("openrouter.ai", 400, json.dumps({"error": error}), "llama")
    assert "messages[1].content must be a string" in words
    assert "Provider returned error" not in words


@pytest.mark.parametrize(
    ("headers", "body", "seconds"),
    [
        ({"retry-after": "20"}, "", 20),
        ({"retry-after-ms": "1500"}, "", 1.5),
        ({}, "Rate limit reached. Please try again in 1m30.5s. Visit example.com", 90.5),
        ({}, "Please retry in 33.4s.", 33.4),
        ({}, "Slow down", 0),
    ],
)
def test_a_limit_says_how_long_it_lasts(headers, body, seconds):
    # "Wait a minute" was said for eight seconds and for five hours alike.
    from cagentic.openai_client import asked_to_wait, explain_refusal

    wait = asked_to_wait(headers, body)
    assert wait == pytest.approx(seconds)
    words, _again = explain_refusal(
        "OpenAI", 429, json.dumps({"error": {"message": body}}), "", wait
    )
    assert ("Wait a minute" in words) is (not seconds)


def _pool_error(reason: str, kind=requests.ConnectionError):
    """As `requests` words it: the reason sits at the end of a wall of text."""
    return kind(
        "HTTPSConnectionPool(host='x', port=443): Max retries exceeded with url: /v1/messages "
        f"(Caused by {reason})"
    )


def _bad_certificate(why: str):
    text = f"[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: {why} (_ssl.c:1035)"
    return _pool_error(
        f"SSLError(SSLCertVerificationError(1, '{text}'))", requests.exceptions.SSLError
    )


_ABORTED = (
    "('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))"
)


@pytest.mark.parametrize(
    ("exc", "says", "again"),
    [
        (
            _pool_error("NameResolutionError(\"Failed to resolve 'x'\")"),
            "Check your internet",
            True,
        ),
        (requests.ConnectionError(_ABORTED), "was lost before it answered", True),
        (requests.ConnectTimeout("timed out"), "your network blocks it", False),
        (requests.ReadTimeout("Read timed out."), "took too long to answer", False),
        (
            _pool_error("ProxyError('Unable to connect to proxy')", requests.exceptions.ProxyError),
            "The proxy that this computer goes online through",
            False,
        ),
        (requests.exceptions.InvalidProxyURL("Please check proxy URL."), "The proxy that", False),
        (_bad_certificate("certificate is not yet valid"), "Set the date and time", False),
        (_bad_certificate("certificate has expired"), "Set the date and time", False),
        (
            _bad_certificate("self-signed certificate in certificate chain"),
            "Something stands between this computer and Anthropic, so nothing was sent.",
            False,
        ),
        (
            _pool_error(
                "SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred'))",
                requests.exceptions.SSLError,
            ),
            "was lost before it answered",
            True,
        ),
    ],
)
def test_each_way_not_to_reach_a_service_has_its_own_advice(exc, says, again):
    # "The secure connection to Anthropic failed. Check your network, then try again." was said for
    # a clock that is wrong as well, where no network helps and trying again even less.
    from cagentic.openai_client import explain_no_answer

    words, retry = explain_no_answer("Anthropic", exc)
    assert says in words
    assert retry is again
    assert not any(noise in words for noise in ("Error", "SSL", "HTTPSConnectionPool", "Errno"))


@pytest.mark.parametrize(
    ("base", "exc", "says"),
    [
        (
            "http://192.168.1.20:1234/v1",
            requests.ConnectTimeout("timed out"),
            "Nothing answers at LM. Start the program that runs there",
        ),
        (
            "https://192.168.1.20:1234/v1",
            _pool_error(
                "SSLError(SSLError(1, '[SSL: WRONG_VERSION_NUMBER] wrong version number'))",
                requests.exceptions.SSLError,
            ),
            "use http:// and not https://",
        ),
        (
            "https://ai.example.org/v1",
            _bad_certificate("self-signed certificate"),
            "This computer doesn't trust the certificate of LM",
        ),
        (
            "https://ai.example.org/v1",
            _bad_certificate("certificate has expired"),
            "the certificate has to be renewed",
        ),
        (
            "localhost:1234/v1",
            requests.exceptions.InvalidSchema("No connection adapters were found"),
            '"LM" isn\'t an address that can be asked.',
        ),
    ],
)
def test_a_service_of_ones_own_that_is_not_reached_says_what_to_change(base, exc, says):
    from cagentic.openai_client import explain_no_answer

    words, retry = explain_no_answer("LM", exc, base)
    assert says in words
    assert not retry


def test_an_address_that_is_none_is_named_without_the_password_in_it():
    from cagentic.openai_client import OpenAIClient

    for base in ("localhost:1234/v1", "http://me:secret@localhost:123456/v1"):
        with pytest.raises(Exception) as failed:
            OpenAIClient("sk-test", base).chat("m", [{"role": "user", "content": "Hi"}])
        assert "isn't an address that can be asked" in str(failed.value)
        assert "localhost" in str(failed.value)
        assert "secret" not in str(failed.value)


def test_one_damaged_certificate_does_not_cut_the_connection_to_everybody(monkeypatch):
    # Python gives up on the whole store of Windows over it, with an error.
    import ssl

    from cagentic import hang_up

    def damaged(_context, *_args):
        raise ssl.SSLError("[ASN1: NOT_ENOUGH_DATA] not enough data")

    monkeypatch.setattr(ssl.SSLContext, "load_default_certs", damaged)
    hang_up.trusted.cache_clear()
    try:
        assert hang_up.trusted().verify_mode.name == "CERT_REQUIRED"
    finally:
        hang_up.trusted.cache_clear()


def test_an_ollama_that_freezes_in_the_middle_of_a_reply_is_not_waited_for_half_an_hour(
    monkeypatch,
):
    import socket
    import threading
    import time

    from cagentic import hang_up
    from cagentic.ollama_client import OllamaClient, OllamaError

    for name, value in {"ANSWERS_WITHIN": 0.1, "QUIET_FOR": 0.1, "LOOKS_EVERY": 0.05}.items():
        monkeypatch.setattr(OllamaClient, name, value)
    with socket.create_server(("127.0.0.1", 0)) as server:

        def one_word_and_then_nothing() -> None:
            while True:
                try:
                    asked, _ = server.accept()
                except OSError:
                    return
                kept.append(asked)
                if b"/api/chat" in asked.recv(65536):
                    word = b'{"message": {"role": "assistant", "content": "Well"}}\n'
                    asked.sendall(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n"
                        % (len(word), word)
                    )

        kept: list[socket.socket] = []
        threading.Thread(target=one_word_and_then_nothing, daemon=True).start()
        client = OllamaClient(f"http://127.0.0.1:{server.getsockname()[1]}")
        began, call = time.monotonic(), hang_up.Call()
        with hang_up.on(call), pytest.raises(OllamaError, match="has stopped responding"):
            list(client.chat_stream("qwen3:8b", [{"role": "user", "content": "hi"}]))
        assert time.monotonic() - began < 10
        assert not call.ended, "the turn goes on over the same call"


@pytest.mark.parametrize("where", ["a page", "a calendar"])
def test_a_server_that_speaks_only_http_has_no_trouble_with_its_certificate(where):
    from cagentic import web

    exc = _pool_error(
        "SSLError(SSLError(1, '[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1032)'))",
        requests.exceptions.SSLError,
    )
    if where == "a page":
        said = web.describe_request_error(exc, "https://192.168.1.1/status")
    else:
        from cagentic import integrations

        said = integrations._why(exc, {"url": "https://192.168.1.1/cal"})
    assert "192.168.1.1 takes no secure connection" in said and "begins with http://" in said
    assert "certificate" not in said and "insecure_ssl" not in said
