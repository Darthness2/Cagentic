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

import pytest
import requests


class TestRequestErrorMessages(unittest.TestCase):
    """The model reads these strings and decides what to do next, so they have
    to name the cause and the fix — not restate the stack."""

    def setUp(self) -> None:
        import requests

        from cagentic.tools import describe_request_error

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
            (self.requests.exceptions.ConnectTimeout("x"), "timed out connecting"),
            (self.requests.exceptions.ReadTimeout("x"), "sent no response in time"),
            (self.requests.exceptions.TooManyRedirects("x"), "too many redirects"),
            (self.requests.exceptions.ProxyError("x"), "proxy refused"),
            (
                self.requests.exceptions.ConnectionError("Connection refused"),
                "refused the connection",
            ),
            (
                self.requests.exceptions.ConnectionError("Name or service not known"),
                "could not resolve",
            ),
        ]
        for exc, expected in cases:
            out = self.describe(exc, "https://example.test/a")
            self.assertIn(expected, out, type(exc).__name__)
            self.assertEqual(len(out.splitlines()), 1, type(exc).__name__)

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

    def test_the_chat_keeps_the_reason_after_restoring(self) -> None:
        js = (
            Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets" / "app.js"
        ).read_text(encoding="utf-8")
        self.assertIn("withReason('The response could not be completed.',outcome.errorText)", js)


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
        self.assertIn("/set ollama.num_ctx", text)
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
        self.assertEqual(str(err), "chat HTTP 500: something odd")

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
        self.assertTrue(errors[0].startswith("the retry failed too: the model crashed"))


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


class _Reply:
    def __init__(self, status: int, body: str) -> None:
        self.status_code, self.text = status, body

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

    monkeypatch.setattr("requests.get", lambda *_a, **_k: _Reply(status, body))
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
        monkeypatch.setattr("requests.get", lambda *_a, body=body, **_k: _Reply(200, body))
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
        "requests.delete", lambda *_a, **_k: _Reply(500, '{"error":"' + jammed + '"}')
    )
    with pytest.raises(OllamaError) as caught:
        OllamaClient().delete_model("qwen3:8b")
    text = str(caught.value)
    assert "qwen3:8b" in text and "still in use" in text
    assert "HTTP" not in text and "sha256" not in text
