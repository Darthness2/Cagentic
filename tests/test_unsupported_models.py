"""A model Ollama can't run: known before the download, and said without raw JSON.

Mete, Mac, Dec 2026: NVIDIA's Dory2.0 took 7.7 GB to download, then showed Ollama's JSON
error, twice over, with advice (update, or another download) that couldn't have helped.
"""

import json
import struct
import threading
import time

import pytest

from cagentic import model_hub, ollama_support, storage
from cagentic.ollama_client import (
    CANT_RUN,
    PROBE_MODEL,
    OllamaClient,
    OllamaError,
    _error_text,
    _explain_http_error,
    explain_unknown_architecture,
)

DORY = json.dumps(
    {
        "error": "llama-server process has terminated: exit status 1: error loading model: "
        "unknown model architecture: 'dory2'\nerror loading model: unknown model architecture: 'dory2'"
    }
)


def _body(text):
    return json.dumps({"error": text})


@pytest.mark.parametrize(
    "status,body,words",
    [
        (500, DORY, "dory2"),
        (500, _body("template: :3:5: executing at <.Name>: nil"), "chat template"),
        (500, _body("error loading model: wrong number of tensors; expected 8, got 7"), "tensors"),
        (500, _body("llama-server process has terminated: signal: killed"), "ran out of memory"),
        (500, _body("CUDA error: out of memory"), "ran out of memory"),
        (500, _body("something\nodd"), "odd"),
        (500, _body("error loading model: " + "x" * 900)[:500], "couldn't load"),
        (400, _body(_body("request too odd")), "request too odd"),
        (404, _body("model 'x' not found"), "isn't installed"),
        (400, _body("max_tokens must be positive"), "“Longest reply” in Settings > Tuning"),
    ],
)
def test_no_error_shows_ollamas_json(status, body, words):
    text = _explain_http_error(status, body)
    assert words in text
    assert '{"' not in text and "\\n" not in text and "llama-server" not in text


def test_the_text_is_found_in_a_cut_off_or_doubly_wrapped_body():
    assert _error_text(_body("first\nsecond" + "y" * 900)[:60]).startswith("first\nsecond")
    assert _error_text(_body(json.dumps({"error": {"message": "inner"}}))) == "inner"
    assert _error_text("plain") == "plain"


def test_an_unknown_architecture_does_not_suggest_another_download_of_it():
    text = _explain_http_error(500, DORY)
    assert text == explain_unknown_architecture("dory2")
    assert text.count("dory2") == 1 and "won't work either" in text


class _Ollama:
    host = "http://localhost:11434"

    def __init__(self, knows=("llama",), version=(0, 40, 25)):
        self.knows, self._version = knows, version
        self.tries, self.deleted, self.inside = 0, [], []

    def version(self):
        return self._version

    def loaded_models(self, strict, timeout):
        return [{"name": name} for name in self.inside]

    def put_blob(self, _digest, data):
        assert data.startswith(b"GGUF") and len(data) < 200
        self.asked = data.rsplit(b"\0", 1)[1].decode()

    def create_stream(self, _name, _files):
        yield {"status": "success"}

    def load_error(self, _name, options):
        assert options["num_gpu"] == 0  # never pushes a loaded model off the graphics card
        self.tries += 1
        if self.asked in self.knows:
            return (
                f"error loading model hyperparameters: key not found: {self.asked}.context_length"
            )
        return f"error loading model: unknown model architecture: '{self.asked}'"

    def delete_model(self, name):
        self.deleted.append(name)


@pytest.fixture(autouse=True)
def _own_config(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))


def test_ollama_is_asked_once_per_version():
    old = _Ollama()
    assert ollama_support.can_run(old, "dory2") is False
    assert ollama_support.can_run(old, "dory2") is False
    assert ollama_support.can_run(old, "llama") is True
    assert old.tries == 2 and old.deleted == [PROBE_MODEL] * 2
    # An update may bring support, so the old answer doesn't outlive it.
    assert ollama_support.can_run(_Ollama(("dory2",), (0, 41, 0)), "dory2") is True


def test_a_test_model_that_was_left_behind_is_deleted():
    # Ollama was ended while it was asked. `ollama list` showed "cagentic-architecture-check" from
    # then on, among the person's own models.
    class Ended(_Ollama):
        def delete_model(self, name):
            raise OllamaError("Ollama isn't running.")

    ollama_support.can_run(Ended(), "dory2")
    ollama_support.known_kinds(Ended())  # it still can't
    ollama = _Ollama()
    ollama_support.known_kinds(ollama)
    ollama_support.known_kinds(ollama)
    assert ollama.deleted == [PROBE_MODEL]  # once, and never without a reason


@pytest.mark.parametrize(
    "told, inside, asks",
    [
        ("", 0, True),
        ("", 1, True),
        ("", 3, False),  # as many as Ollama keeps by itself
        ("0", 1, True),
        ("1", 0, True),
        ("1", 1, False),
        ("4", 3, True),
    ],
)
def test_asking_costs_no_loaded_model_its_place(monkeypatch, told, inside, asks):
    # With OLLAMA_MAX_LOADED_MODELS=1, Ollama 0.40.25 freed the 36 GB model somebody was chatting
    # with for a test file of fifty bytes, because they had opened a repository on Hugging Face.
    monkeypatch.setenv("OLLAMA_MAX_LOADED_MODELS", told)
    ollama = _Ollama()
    ollama.inside = [f"model-{n}" for n in range(inside)]
    assert ollama_support.can_run(ollama, "dory2") is (False if asks else None)
    assert ollama.tries == asks
    ollama.inside = []  # what couldn't be asked isn't taken for an answer
    assert ollama_support.can_run(ollama, "dory2") is False


def test_what_another_computers_ollama_keeps_is_not_known(monkeypatch):
    monkeypatch.setenv("OLLAMA_MAX_LOADED_MODELS", "4")
    ollama = _Ollama()
    ollama.host, ollama.inside = "http://192.168.1.20:11434", ["one"]
    assert ollama_support.can_run(ollama, "dory2") is None and not ollama.tries


def test_an_answer_about_another_file_is_no_answer():
    # The app and a terminal asked at the same moment, under the same test name.
    class Shared(_Ollama):
        def load_error(self, _name, _options):
            return "error loading model: unknown model architecture: 'dory2'"

    assert ollama_support.can_run(Shared(), "llama") is None
    assert ollama_support.can_run(Shared(), "dory2") is False


def test_an_unclear_answer_never_blocks_a_model():
    class Busy(_Ollama):
        def load_error(self, _name, _options):
            return "server busy, please try again"

    class Gone(_Ollama):
        def version(self):
            raise OSError("down")

    assert ollama_support.why_not(Busy(), "dory2") == ""
    assert ollama_support.why_not(Gone(), "dory2") == ""
    assert ollama_support.can_run(_Ollama(), "clip") is None  # a vision part, not the model


def test_a_failed_load_check_is_remembered_for_that_ollama_only():
    ollama = _Ollama()
    ollama_support.remember_failure(ollama, "hf.co/a/b:Q4", explain_unknown_architecture("dory2"))
    assert "dory2" in ollama_support.installed_problem(ollama, "hf.co/a/b:Q4", "llama")
    newer = _Ollama(version=(0, 41, 0))
    assert ollama_support.installed_problem(newer, "hf.co/a/b:Q4", "llama") == ""
    # Too little memory today says nothing about tomorrow.
    ollama_support.remember_failure(ollama, "hf.co/a/b:Q4", "This model ran out of memory.")
    assert ollama_support.installed_problem(ollama, "hf.co/a/b:Q4", "llama") == ""


def test_a_failed_load_belongs_to_the_file_not_to_its_name():
    from cagentic.ollama_client import CANT_RUN

    ollama = _Ollama()
    ollama.list_models_detailed = lambda: [
        {"name": "hf.co/a/b:Q4", "digest": "old"},
        {"name": "mine:latest", "digest": "old"},  # `ollama cp`
        {"name": "hf.co/c/d:Q4", "digest": "other"},
    ]

    def problem(name, digest):
        return ollama_support.installed_problem(ollama, name, "llama", digest)

    ollama_support.remember_failure(ollama, "hf.co/a/b:Q4", f"{CANT_RUN}: it can't read this file.")
    assert "can't read" in problem("hf.co/a/b:Q4", "old")
    assert "can't read" in problem("mine:latest", "old")
    assert problem("hf.co/c/d:Q4", "other") == ""
    assert problem("hf.co/a/b:Q4", "new") == ""  # repaired and downloaded again
    assert "can't read" in problem("hf.co/a/b:Q4", "")  # somebody who only knows the name
    ollama_support.remember_failure(ollama, "hf.co/a/b:Q4", None)  # it loads after all
    assert problem("hf.co/a/b:Q4", "old") == problem("mine:latest", "old") == ""


@pytest.mark.parametrize("ask", [False, True])
def test_a_long_list_looks_up_what_is_known_once(monkeypatch, ask):
    # 204 models were 514 looks into the database, for every list there is: a quarter of a second
    # here, and more where a virus scanner looks at every file that is opened.
    from cagentic.ollama_client import CANT_RUN

    ollama, looks, real = _Ollama(), [], storage._open
    listed = [
        {"name": f"hf.co/a/b{n}-GGUF:Q4", "digest": f"d{n}", "details": {"family": "llama"}}
        for n in range(200)
    ]
    ollama.list_models_detailed = lambda: listed
    ollama_support.remember_failure(ollama, listed[7]["name"], f"{CANT_RUN}: it can't be read.")
    ollama_support.can_run(ollama, "llama")
    monkeypatch.setattr(storage, "_open", lambda path: looks.append(path) or real(path))
    said = ollama_support.known_problems(ollama, listed, ask=ask)
    assert [n for n, why in enumerate(said) if why] == [7]
    assert len(looks) <= 3


class _Reader(_Ollama):
    """An Ollama that is shown one tensor and says whether it can read numbers packed that way."""

    def __init__(self, *formats, **kw):
        super().__init__(**kw)
        self.formats, self.shown = formats, []

    def put_blob(self, _digest, data):
        at = data.rindex(b"test") + 4
        _dims, numbers, self.format, _offset = struct.unpack_from("<IQIQ", data, at)
        assert len(data) < 5000 and numbers == 256
        self.shown.append(self.format)

    def create_stream(self, _name, _files):
        yield {"status": "parsing GGUF"}
        if self.format in self.formats:
            yield {"status": "success"}
        else:
            yield {"error": 'unsupported tensor "test" size overflows'}


@pytest.mark.parametrize(
    "tag,number",
    [
        ("PTQ1_0", 143),
        ("Muse-Glimmer-1.5-30B-EQ3.gguf", 10103),  # Magnitude's own
        ("Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf", 142),  # its draft head is what has 8 bits
        ("maple-preview-TQ2_0-head-Q4_K.gguf", 35),
        ("phi-4-Q4_0_4_8", 32),
        ("NemoChonk-Nano-95B-A7B-Q4_ROCMFP4_FAST-MXFP4", 101),
        ("Muse-Glimmer-1.5-30B-NVFP4.gguf", 40),
        ("Ternary-Bonsai-8B-Q2_0_g64.gguf", 42),
        ("Qwen4-35B-A3B-FP8", 43),
        # Made from a file in that format, and unsloth's name for a mixture of common ones.
        ("Qwen3.8-27B-FP8-derived-BF16", None),
        ("UD-TQ1_0", None),
        ("Q4_K_M", None),
        ("gemma-4-12B-it-qat-q4_0-Q4_K.gguf", None),
    ],
)
def test_a_format_ollama_cannot_read_is_known_by_the_files_name(tag, number):
    # AtomicChat's Bonsai (Dec 2026) had a green "Runs well" and was the recommended file. After
    # the download: "unsupported tensor", and there was nothing anybody could have done.
    ollama = _Reader()
    why = ollama_support.unreadable(ollama, f"hf.co/a/NVFP4-GGUF:{tag}")
    assert ollama.shown == ([number] if number else [])
    if number:
        assert why.startswith(CANT_RUN) and "Another file of the same model may work" in why
        assert ollama_support.unreadable(_Reader(number), f"hf.co/a/b:{tag}") == why  # remembered
        newer = _Reader(number, version=(0, 41, 0))
        assert ollama_support.unreadable(newer, f"hf.co/a/b:{tag}") == ""
    else:
        assert why == ""


def test_a_format_is_only_asked_about_for_hugging_face_files():
    ollama = _Reader()
    # On a Mac, "nvfp4" in Ollama's own library is a model for another engine of its own.
    assert ollama_support.unreadable(ollama, "qwen3.5:35b-a3b-nvfp4") == ""
    assert ollama_support.unreadable(ollama, "") == "" and ollama.shown == []


def test_an_unclear_answer_about_a_format_never_blocks_a_file():
    class Full(_Reader):
        def create_stream(self, _name, _files):
            yield {"error": "write /root/.ollama/blobs: no space left on device"}

    class Off(_Reader):
        def version(self):
            raise OSError("down")

    assert ollama_support.unreadable(Full(), "hf.co/a/b:PTQ1_0") == ""
    assert ollama_support.unreadable(Off(), "hf.co/a/b:PTQ1_0") == ""


def test_an_installed_file_in_a_format_ollama_cannot_read_says_so():
    ollama = _Reader()
    ollama.knows = ("qwen35",)
    why = ollama_support.installed_problem(ollama, "hf.co/a/Bonsai-9B-gguf:PTQ1_0", "qwen35")
    assert "PTQ1_0" in why


def test_the_test_model_is_never_listed(monkeypatch):
    class Tags:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": f"{PROBE_MODEL}:latest"}, {"name": "qwen3:8b"}]}

    monkeypatch.setattr("cagentic.ollama_client.requests.get", lambda *_a, **_k: Tags())
    assert OllamaClient().list_models() == ["qwen3:8b"]
    assert [m["name"] for m in OllamaClient().list_models_detailed()] == ["qwen3:8b"]


def test_a_model_that_cannot_run_is_not_downloaded_unless_asked_to():
    pulled = []

    class Client:
        def pull_stream(self, model):
            pulled.append(model)
            yield {"status": "success"}

    manager = model_hub.PullManager(Client, check=lambda _name: "Ollama can't run this model yet.")

    def run(**kw):
        manager.start("hf.co/a/b:Q4", **kw)
        deadline = time.time() + 5
        while manager.active() and time.time() < deadline:
            time.sleep(0.01)
        return manager.list()[0]

    entry = run()
    assert (entry["state"], entry["blocked"], pulled) == ("error", True, [])
    assert "can't run this model yet" in entry["error"]
    assert run(anyway=True)["state"] == "done" and pulled == ["hf.co/a/b:Q4"]


def test_the_architecture_comes_from_hugging_face(monkeypatch):
    asked = []

    def get(path, params=None):
        asked.append(path)
        return {"gguf": {"architecture": "dory2", "context_length": 262144}}

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", get)
    assert model_hub.architecture("hf.co/nvidia/Dory-GGUF:BF16") == "dory2"
    assert model_hub.architecture("nvidia/Dory-GGUF") == "dory2"
    assert model_hub.architecture("qwen3:8b") == ""  # Ollama's own library
    assert asked == ["/models/nvidia/Dory-GGUF"]
    model_hub.clear_cache()


def _gguf_start(architecture):
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + text("general.architecture")
    return head + struct.pack("<I", 8) + text(architecture) + text("general.name")


@pytest.mark.parametrize("reported", ["dflash", "clip", "controlvector", "deepseek4-vision", ""])
def test_the_architecture_is_the_models_not_that_of_a_file_beside_it(monkeypatch, reported):
    # Hugging Face looks at one file of a repository, often the first. For
    # prism-ml/Ternary-Bonsai-2-9B-gguf (2.8 million downloads) that is a draft head, so all
    # its models were blocked: "built in a new way ("dflash") that your Ollama doesn't know".
    read = []

    def get(path, params=None):
        if path.endswith("/tree/main"):
            files = {"Bonsai-9B-DFlash2-Q8_0.gguf": 1, "Bonsai-9B-Q2_0.gguf": 2, "a.gguf": 3}
            return [{"type": "file", "path": p, "size": s} for p, s in files.items()]
        return {"gguf": {"architecture": reported}}

    def head(repo, path):
        read.append((repo, path))
        return _gguf_start("qwen35")

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", get)
    monkeypatch.setattr(model_hub, "_file_head", head)
    assert model_hub.architecture("prism/Bonsai-gguf") == "qwen35"
    assert model_hub.architecture("hf.co/prism/Bonsai-gguf:Q2_0") == "qwen35"
    assert len(read) == 1 and "DFlash" not in read[0][1]
    model_hub.clear_cache()


# -- in every list -----------------------------------------------------------------------------


@pytest.fixture
def lists(monkeypatch, tmp_path):
    """The menu, the Installed tab and the settings of an app beside an Ollama with four models."""
    from cagentic import gateway as gateway_module
    from cagentic import providers
    from cagentic.agent import Agent
    from cagentic.gateway import Gateway

    def row(name, digest, family="llama"):
        return {"name": name, "size": 10**9, "digest": digest, "details": {"family": family}}

    class Lists:
        rows = [
            row("qwen3:8b", "sha256:a", "qwen3"),
            row("dory9:7b", "sha256:b"),
            row("copy-of-it:latest", "sha256:b"),
            row("hf.co/a/new-GGUF:Q4_K_M", "sha256:c", "dory2"),
        ]
        version = (0, 40, 25)
        asked: list[str] = []

        def menu(self) -> dict[str, str]:
            groups = self.gateway.model_catalog()["groups"]
            return {m["spec"]: m["unsupported"] for g in groups for m in g["models"]}

        def tab(self) -> dict[str, str]:
            return {m["name"]: m["unsupported"] for m in self.gateway.installed_models()["models"]}

    lists = Lists()
    lists.asked = []

    def probe(_client, architecture):
        lists.asked.append(architecture)
        return architecture != "dory2"

    monkeypatch.setattr(ollama_support, "_probe", probe)
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: list(lists.rows))
    monkeypatch.setattr(OllamaClient, "version", lambda _self: lists.version)
    monkeypatch.setattr("cagentic.local_models.installed", lambda *_a, **_k: [])
    lists.client = OllamaClient()
    agent = Agent(lists.client, "qwen3:8b", tmp_path)
    lists.gateway = Gateway(agent, {"gateway": {"port": 19571}}, port=19571)
    return lists


def test_every_list_says_what_ollama_cannot_run(lists):
    # The check after the download had found out, and one line further up, in the menu and on the
    # Installed tab, the same model was offered with "Use". After a restart nothing said it.
    why = f"{CANT_RUN}: it is built in a new way."
    ollama_support.remember_failure(lists.client, "dory9:7b", why)
    known = {"qwen3:8b": "", "dory9:7b": why, "copy-of-it:latest": why}
    hub = "hf.co/a/new-GGUF:Q4_K_M"
    # The menu asks Ollama nothing that could take time; the tab does, and then both know.
    assert lists.menu() == {**known, hub: ""}
    assert lists.asked == []
    assert lists.tab() == {**known, hub: explain_unknown_architecture("dory2")}
    assert lists.menu() == lists.tab()
    assert lists.asked == ["dory2"]
    # A repaired file under the same name doesn't pay for the old one.
    lists.rows[1] = {**lists.rows[1], "digest": "sha256:new"}
    assert lists.menu()["dory9:7b"] == "" and lists.menu()["copy-of-it:latest"] == why
    # An update of Ollama may bring what was missing.
    lists.version = (0, 41, 0)
    assert set(lists.menu().values()) == {""}


def test_a_busy_ollama_does_not_hold_up_the_lists(lists, monkeypatch):
    # Asked what it can run, Ollama answers after the model it is loading: minutes for a big one.
    # The Installed tab waited for that, and everything else that wanted to know after it.
    release = threading.Event()
    monkeypatch.setattr(ollama_support, "_probe", lambda *_a: release.wait(10))
    lists.gateway.ASK_WHAT_RUNS = 0.2
    try:
        began = time.monotonic()
        assert set(lists.tab().values()) == {""}
        assert set(lists.menu().values()) == {""}
        assert time.monotonic() - began < 2
    finally:
        release.set()
