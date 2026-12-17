"""The in-app model browser: Hugging Face search, quant listing, and Ollama pulls.

No network: the Hub is replaced at `model_hub._hf_get`, Ollama at the client
the PullManager is handed, and `requests` where the Ollama client itself is
under test.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from cagentic import model_hub
from cagentic.ollama_client import OllamaClient, OllamaError


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_hub.clear_cache()
    yield
    model_hub.clear_cache()


# ------------------------------------------------------------ quant labels --


@pytest.mark.parametrize(
    "filename, quant",
    [
        ("Qwen2.5-7B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
        ("qwen2.5-7b-instruct-q4_k_m.gguf", "Q4_K_M"),
        ("model.Q8_0.gguf", "Q8_0"),
        ("Llama-3.2-3B-Instruct-IQ4_XS.gguf", "IQ4_XS"),
        ("Qwen3-30B-A3B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
        ("gemma-3-27b-it-BF16.gguf", "BF16"),
        ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
        ("Q4_K_M/big-model-Q4_K_M-00001-of-00003.gguf", "Q4_K_M"),
        ("ggml-model.gguf", ""),
    ],
)
def test_quant_label_is_read_from_the_filename(filename, quant):
    assert model_hub.quant_of(filename) == quant


# ----------------------------------------------------------- Hugging Face --


def _tree(*entries):
    return [{"type": "file", "path": p, "size": s} for p, s in entries]


def test_files_are_grouped_by_quant_with_an_ollama_tag_each(monkeypatch):
    tree = _tree(
        ("README.md", 100),
        ("Model-Q8_0.gguf", 8_000),
        ("Model-Q4_K_M.gguf", 4_000),
        ("Model-Q2_K.gguf", 2_000),
        ("mmproj-Model-f16.gguf", 900),
        ("Big/Model-F16-00001-of-00002.gguf", 10_000),
        ("Big/Model-F16-00002-of-00002.gguf", 6_000),
    )
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    info = model_hub.hf_files("someone/Model-GGUF")

    labels = [q["quant"] for q in info["quants"]]
    assert labels == ["Q2_K", "Q4_K_M", "Q8_0", "F16"]  # small → large
    assert info["recommended"] == "hf.co/someone/Model-GGUF:Q4_K_M"
    f16 = info["quants"][-1]
    assert f16["split"] is True and f16["size"] == 16_000
    # The vision projector is noted, not offered as a model to download.
    assert info["vision"] is True
    assert all("mmproj" not in f for q in info["quants"] for f in q["files"])


def test_draft_heads_are_not_quants_and_split_ones_are_not_recommended(monkeypatch):
    # unsloth/Qwen4-35B-A3B-GGUF, Dec 2026: every real quant is two files, and the only single
    # files are speculative-decoding heads under MTP/. The 240 MB dflash head became the
    # "Q4_K_M" row and the recommendation; pulling it failed.
    tree = _tree(
        ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23_700),
        ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 11_500),
        ("UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", 16_200),
        ("UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf", 11_500),
        ("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 240),
        ("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2_010),
        ("mmproj-BF16.gguf", 903),
    )
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    info = model_hub.hf_files("unsloth/Qwen4-35B-A3B-GGUF")

    assert [q["quant"] for q in info["quants"]] == ["UD-Q2_K_XL", "UD-Q4_K_M"]
    assert all(q["split"] for q in info["quants"])
    assert all("MTP/" not in f for q in info["quants"] for f in q["files"])
    assert info["recommended"] == ""


def test_an_untagged_single_file_pulls_the_bare_repo(monkeypatch):
    monkeypatch.setattr(
        model_hub, "_hf_get", lambda path, params=None: _tree(("ggml-model.gguf", 5))
    )
    info = model_hub.hf_files("a/b")
    assert [q["model"] for q in info["quants"]] == ["hf.co/a/b"]


@pytest.mark.parametrize("repo", ["", "nouser", "a/b/c", "../etc", "a/..", "a/b c", "a/b?x=1"])
def test_invalid_repo_ids_never_reach_the_network(monkeypatch, repo):
    def boom(*_a, **_k):
        raise AssertionError("network called")

    monkeypatch.setattr(model_hub, "_hf_get", boom)
    with pytest.raises(model_hub.HubError):
        model_hub.hf_files(repo)


def test_search_maps_hub_fields_and_falls_back_without_expand(monkeypatch):
    calls = []

    def fake(path, params=None):
        calls.append(params)
        if any(k == "expand[]" for k, _ in params):
            raise model_hub.HubError("Hugging Face returned an error (400).")
        return [
            {
                "id": "bartowski/Qwen-GGUF",
                "downloads": 12,
                "likes": 3,
                "pipeline_tag": "image-text-to-text",
                "gguf": {"total": 7_600_000_000, "context_length": 32768},
            },
            {"id": "not-a-repo"},
        ]

    monkeypatch.setattr(model_hub, "_hf_get", fake)
    results = model_hub.search_hf("qwen", "downloads")

    assert len(calls) == 2  # expanded request refused, plain one served
    assert ("search", "qwen") in calls[1] and ("filter", "gguf") in calls[1]
    assert ("sort", "downloads") in calls[1]
    assert results == [
        {
            "id": "bartowski/Qwen-GGUF",
            "base": "",
            "author": "bartowski",
            "name": "Qwen-GGUF",
            "downloads": 12,
            "likes": 3,
            "updated": "",
            "pipeline": "image-text-to-text",
            "gated": False,
            "params": 7_600_000_000,
            "architecture": "",
            "context_length": 32768,
            "vision": True,
        }
    ]


def test_search_results_are_cached_briefly(monkeypatch):
    count = {"n": 0}

    def fake(path, params=None):
        count["n"] += 1
        return []

    monkeypatch.setattr(model_hub, "_hf_get", fake)
    model_hub.search_hf("llama")
    model_hub.search_hf("LLAMA")
    assert count["n"] == 1


def test_library_search_matches_name_and_description():
    names = [m["name"] for m in model_hub.search_library("embedding")]
    assert "nomic-embed-text" in names
    assert all(
        m["url"].startswith("https://ollama.com/library/") for m in model_hub.search_library("")
    )


# ------------------------------------------------------------- downloads --


class _FakeClient:
    def __init__(self, events, gate: threading.Event | None = None):
        self.events = events
        self.gate = gate
        self.closed = False

    def pull_stream(self, model):
        try:
            for i, event in enumerate(self.events):
                if self.gate is not None and i == 1:
                    self.gate.wait(5)
                yield event
        finally:
            self.closed = True


def _wait(manager, model, state, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for entry in manager.list():
            if entry["model"] == model and entry["state"] == state:
                return entry
        time.sleep(0.01)
    raise AssertionError(f"{model} never reached {state}: {manager.list()}")


def test_pull_sums_layer_progress_and_refreshes_models_when_done():
    events = [
        {"status": "pulling manifest"},
        {"status": "pulling a", "digest": "a", "total": 100, "completed": 50},
        {"status": "pulling b", "digest": "b", "total": 300, "completed": 300},
        {"status": "pulling a", "digest": "a", "total": 100, "completed": 100},
        {"status": "success"},
    ]
    refreshed = threading.Event()
    manager = model_hub.PullManager(lambda: _FakeClient(events), on_change=refreshed.set)

    manager.start("qwen3:8b")
    entry = _wait(manager, "qwen3:8b", "done")

    assert (entry["completed"], entry["total"]) == (400, 400)
    assert refreshed.is_set()
    assert not manager.active()


def test_pull_error_lands_in_a_final_state_with_a_readable_message():
    events = [{"status": "pulling manifest"}, {"error": "pull model manifest: file does not exist"}]
    manager = model_hub.PullManager(lambda: _FakeClient(events))
    manager.start("hf.co/a/b:Q4_K_M")
    entry = _wait(manager, "hf.co/a/b:Q4_K_M", "error")
    assert "wasn't found" in entry["error"]


def test_cancel_stops_the_stream_and_closes_the_connection():
    gate = threading.Event()
    client = _FakeClient(
        [{"status": "pulling manifest"}, {"status": "pulling a", "digest": "a", "total": 9}], gate
    )
    manager = model_hub.PullManager(lambda: client)
    manager.start("llama3.2:3b")
    assert manager.active()
    assert manager.cancel("llama3.2:3b")
    gate.set()
    _wait(manager, "llama3.2:3b", "cancelled")
    assert client.closed


def test_starting_the_same_pull_twice_does_not_spawn_a_second_download():
    gate = threading.Event()
    starts = {"n": 0}

    def factory():
        starts["n"] += 1
        return _FakeClient([{"status": "pulling manifest"}, {"status": "success"}], gate)

    manager = model_hub.PullManager(factory)
    manager.start("phi4")
    manager.start("phi4")
    gate.set()
    _wait(manager, "phi4", "done")
    assert starts["n"] == 1


@pytest.mark.parametrize("name", ["", "../x", "a b", "-rf", "x;rm"])
def test_invalid_model_names_are_refused(name):
    manager = model_hub.PullManager(lambda: _FakeClient([]))
    with pytest.raises(ValueError):
        manager.start(name)


# ------------------------------------------------------------ Ollama client --


class _Resp:
    def __init__(self, status=200, lines=(), text=""):
        self.status_code = status
        self._lines = [json.dumps(x).encode() if isinstance(x, dict) else x for x in lines]
        self.text = text
        self.closed = False

    def iter_lines(self):
        yield from self._lines

    def close(self):
        self.closed = True


def test_pull_stream_yields_events_and_closes(monkeypatch):
    resp = _Resp(lines=[{"status": "pulling manifest"}, b"", b"not json", {"status": "success"}])
    seen = {}

    def fake_post(url, json=None, stream=None, timeout=None):
        seen.update(url=url, body=json, stream=stream)
        return resp

    monkeypatch.setattr("cagentic.ollama_client.requests.post", fake_post)
    client = OllamaClient(host="http://localhost:11434")
    events = list(client.pull_stream("qwen3:8b"))

    assert events == [{"status": "pulling manifest"}, {"status": "success"}]
    assert seen == {
        "url": "http://localhost:11434/api/pull",
        "body": {"model": "qwen3:8b", "stream": True},
        "stream": True,
    }
    assert resp.closed


def test_delete_model_reports_a_missing_model(monkeypatch):
    monkeypatch.setattr("cagentic.ollama_client.requests.delete", lambda *a, **k: _Resp(status=404))
    with pytest.raises(OllamaError, match="not installed"):
        OllamaClient().delete_model("nope:1b")


# ------------------------------------------------------------------ gateway --


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    from cagentic import config
    from cagentic.agent import Agent
    from cagentic.gateway import Gateway

    cfg = config.load()
    root = tmp_path / "ws"
    root.mkdir()
    agent = Agent(client=OllamaClient(), model="llama3.2:3b", root=root, config=cfg)
    return Gateway(agent, cfg, port=0)


def test_installed_models_reports_ollama_being_down_without_an_error_key(gateway, monkeypatch):
    def down(self):
        raise OllamaError("Ollama isn't running")

    monkeypatch.setattr(OllamaClient, "list_models_detailed", down)
    result = gateway.installed_models()
    # The page's api() helper treats an `error` key as a failed request, so an
    # unreachable Ollama has to be a state, not an error.
    assert result["available"] is False and "error" not in result


def test_installed_models_are_labelled_by_source(gateway, monkeypatch):
    monkeypatch.setattr(
        OllamaClient,
        "list_models_detailed",
        lambda self: [
            {"name": "hf.co/a/b:Q4_K_M", "size": 5, "details": {"quantization_level": "Q4_K_M"}},
            {"name": "llama3.2:3b", "size": 2, "details": {"parameter_size": "3.2B"}},
        ],
    )
    sources = {m["name"]: m["source"] for m in gateway.installed_models()["models"]}
    assert sources == {"hf.co/a/b:Q4_K_M": "huggingface", "llama3.2:3b": "ollama"}


def test_deleting_the_active_model_is_refused(gateway):
    result, status = gateway.delete_local_model(gateway._model_spec)
    assert status == 409 and "in use" in result["error"]


def test_a_running_download_holds_off_the_auto_reloader(gateway):
    gate = threading.Event()
    gateway.pulls = model_hub.PullManager(
        lambda: _FakeClient([{"status": "pulling manifest"}, {"status": "success"}], gate)
    )
    gateway.pulls.start("qwen3:8b")
    try:
        assert gateway.is_busy()
    finally:
        gate.set()
    _wait(gateway.pulls, "qwen3:8b", "done")
    assert not gateway.is_busy()


def test_model_routes_need_the_token_and_validate_input(gateway, monkeypatch):
    import socket
    import urllib.error
    import urllib.request

    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: [])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        gateway.requested_port = gateway.port = probe.getsockname()[1]
    assert gateway.start(), gateway.error
    try:
        base = f"http://127.0.0.1:{gateway.port}"

        def call(path, body=None, token=True):
            headers = {"Content-Type": "application/json"}
            if token:
                headers["X-Cagentic-Token"] = gateway.token
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base + path, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, None

        for path in ("/api/models/installed", "/api/models/pulls", "/api/models/hf/search"):
            assert call(path, token=False)[0] == 403
        assert call("/api/models/pull", {"model": "x"}, token=False)[0] == 403
        assert call("/api/models/hf/search?q=qwen&sort=likes") == (200, {"results": []})
        assert call("/api/models/pull", {"model": "../../etc"})[0] == 400
        status, payload = call("/api/models/library?q=gemma")
        assert status == 200 and {"gemma3", "gemma4"} <= {m["name"] for m in payload["results"]}
    finally:
        gateway.stop()
