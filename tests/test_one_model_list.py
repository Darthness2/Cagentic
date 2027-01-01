"""Models of both local engines are one list with one set of buttons (Mete, Dec 2026).

Magnitude had its own tab, list, download bar and menu group beside Ollama's. These hold the two
together: one route per action, one row per model, and the engine picked for the person.
"""

from __future__ import annotations

import threading
import time

import pytest

from cagentic import (
    desktop,
    hang_up,
    hardware,
    local_models,
    magnitude,
    magnitude_verdicts,
    model_choice,
    model_hub,
    ollama_client,
    ollama_support,
    picture_part,
    providers,
    pull_progress,
    pull_records,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.magnitude_client import MagnitudeClient
from cagentic.model_memory import Answer, Latest, model_key
from cagentic.ollama_client import ModelMissingError, OllamaClient, OllamaUnreachableError

GB = 1024**3
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
BIG_ID = f"hf:{REPO}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
BIG = f"magnitude:{BIG_ID}"
CARD = hardware.Hardware(ram=32 * GB, gpu="Card", vram=16 * GB)


def row(model=BIG_ID, state="installed", **over):
    return {
        **magnitude.simplify({"modelId": model}),
        **{"name": "Qwen4 35B A3B", "quant": "UD-Q4_K_M", "size": 35 * GB, "params": 35 * 10**9},
        **{"state": state, "fit": "yes", "gpu": 12 * GB, "ram": 4 * GB},
        **over,
    }


class Engine:
    """Magnitude as this app sees it, without the program."""

    def __init__(self):
        self.asked: list[tuple[str, str]] = []
        self.shown: list[dict] = []
        self.suggested: list[dict] = []
        self.refuse: Exception | None = None
        self.alive = True
        self.trouble = "Magnitude, which runs this model, didn't start."
        self.installed = self.started = 0
        self.broken = False
        self.noted: set[str] = set()
        self.thrown_away: list[str] = []
        self.verdicts: dict[str, dict] = {}
        self.inspected: list[str] = []

    @property
    def looked(self):
        return time.monotonic()

    def rows(self):
        return [dict(m) for m in self.shown]

    def look(self, _patience):
        return Answer(1, self.rows(), None)

    def known_models(self):
        return [m for m in self.rows() if m["external"]]

    def changed(self):
        pass

    def let_go(self, model):
        self.asked.append(("stop", model))

    def forget_found(self, models):
        self.asked += [("forget", model) for model in models]

    def inspect(self, repo):
        self.inspected.append(repo)
        if self.refuse:
            raise self.refuse
        return self.verdicts

    def picks(self):
        return self.suggested

    def ensure(self):
        self.started += not self.alive
        self.alive = True
        return True

    def install(self, _wanted=None, update=False):
        self.installed += 1
        self.updated = update
        self.broken, self.alive = False, True  # the real one comes back only once it has started

    def follow(self, model):
        return next((m for m in self.rows() if m["id"] == model), None)

    def note(self, model):
        self.noted.add(model)

    def unfinished(self):
        return {model: 0.0 for model in self.noted}

    def clean_up(self):
        self.thrown_away += self.noted
        return list(self.noted)

    def finished(self, model):
        self.noted.discard(model)

    def discard(self, model):
        self.finished(model)
        self.thrown_away.append(model)
        return True

    def act(self, action, model, wanted=None):
        self.asked.append((action, model))
        if action == "pull" and self.refuse:
            raise self.refuse

    def delete(self, model):
        self.asked.append(("rm", model))
        self.shown = [m for m in self.shown if m["id"] != model]

    def limit_context(self, _model):
        pass

    def context_sizes(self, _model):
        return [32768, 65536, 131072]

    def set_context(self, model, tokens):
        self.asked.append(("context", model, tokens))

    def stop(self):
        pass


@pytest.fixture()
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    fake = Engine()
    monkeypatch.setattr(magnitude, "engine", fake)
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: fake.alive)
    monkeypatch.setattr(magnitude_verdicts, "asking", magnitude_verdicts.Asking())
    monkeypatch.setattr(local_models, "_gone", set())
    monkeypatch.setattr(local_models, "TAKES_A_LOOK", 0.2)
    monkeypatch.setattr(local_models.Downloads, "ASK_EVERY", 0.01)
    monkeypatch.setattr(local_models.Downloads, "MISSING", 0.05)
    monkeypatch.setattr(local_models.Downloads, "RETRY_DELAYS", (0.01, 0.01))
    return fake


def failing(tag, **facts):
    failure = {"_tag": tag, **facts}
    problem, short_of = magnitude._failure(failure), magnitude._short_of(failure)
    return row(state="failed", error=problem.text, problem=problem, short_of=short_of)


def coming(done, total=9, **over):
    return row(state="downloading", stage="downloading", completed=done, total=total, **over)


@pytest.fixture()
def gateway(engine, monkeypatch, tmp_path):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: CARD)
    monkeypatch.setattr(OllamaClient, "list_models", lambda _self: ["qwen3:8b"])
    monkeypatch.setattr(
        OllamaClient, "list_models_detailed", lambda _self: [{"name": "qwen3:8b", "size": 5 * GB}]
    )
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_k: [])
    agent = Agent(OllamaClient(), "qwen3:8b", tmp_path, stream=True)
    served = Gateway(agent, {}, port=0)
    yield served
    for pulls in (served.pulls, served.big_pulls):  # one clearing up would do so in the next test
        pulls.stop(5)


def until(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = check()
        if found:
            return found
        time.sleep(0.01)
    raise AssertionError("it never happened")


def pull(gateway, state, spec=BIG):
    return until(
        lambda: next(
            (p for p in gateway.list_pulls() if p["model"] == spec and p["state"] == state), None
        )
    )


# -- which engine ------------------------------------------------------------


@pytest.mark.parametrize(
    ("architecture", "size", "installed", "expected"),
    [
        ("qwen4exp", 5, True, "ollama"),  # fits: Ollama is the default
        ("qwen4exp", 24, False, "ollama"),  # slow there, but not worth a second program
        ("qwen4exp", 24, True, "magnitude"),
        ("qwen4exp", 60, False, "magnitude"),  # Ollama can't run it at all
        ("llama", 60, True, "ollama"),  # not a kind Magnitude is any better at
        ("gemma4", 60, True, "ollama"),
    ],
)
def test_magnitude_only_gets_what_ollama_does_badly(architecture, size, installed, expected):
    got = local_models.engine_for(architecture, "x/Model", size * GB, CARD, installed=installed)
    assert got == expected


def test_a_family_with_both_kinds_is_told_apart_by_its_name():
    assert magnitude.suits("gemma4", "unsloth/gemma-4-26B-A4B-it-GGUF")
    assert not magnitude.suits("gemma4", "unsloth/gemma-4-12B-it-GGUF")


def runs_all(gateway):
    """An Ollama that has been asked about every kind of model here, and can run them."""
    kinds = dict.fromkeys(("qwen4exp", "llama", "phi3", "qwen35", "nemochonk"), "")
    gateway._kinds = Latest(lambda: kinds)


def files(monkeypatch):
    def quant(label, size):
        name = f"UD-{label}/Qwen4-35B-A3B-UD-{label}"
        return {
            **{"quant": f"UD-{label}", "label": f"UD-{label}", "size": size * GB, "split": True},
            "files": [f"{name}-0000{n}-of-00002.gguf" for n in (2, 1)],
            **{"downloadable": True, "model": f"hf.co/{REPO}:UD-{label}"},
        }

    info = {"repo": REPO, "quants": [quant("Q2_K", 10), quant("Q4_K_M", 30), quant("Q8_0", 60)]}
    info |= {"recommended": f"hf.co/{REPO}:UD-Q4_K_M", "vision": False}
    monkeypatch.setattr(model_hub, "hf_files", lambda _repo: info)
    monkeypatch.setattr(model_hub, "architecture", lambda _repo: "qwen4exp")
    monkeypatch.setattr(model_hub, "_described", lambda _repo: {})


def test_one_file_list_sends_each_size_where_it_runs(gateway, monkeypatch):
    files(monkeypatch)
    runs_all(gateway)
    small, middle, large = gateway.hub_files(REPO)["quants"]
    # One rule for both engines: these used to be "Runs well", "Should run" and "Might run", and
    # the last was for 60 GB on a computer with 48.
    assert (small["model"], small["fit"]) == (f"hf.co/{REPO}:UD-Q2_K", "good")
    assert small["fit_note"] == "Fits your graphics card"
    assert (middle["model"], middle["fit"]) == (BIG, "good")
    assert "a small part of it works at a time" in middle["fit_note"]
    assert large["model"].startswith("magnitude:") and large["fit"] == "slow"
    assert "from the disk" in large["fit_note"]
    # One that is already in Ollama stays there, and so does one Magnitude said no to.
    monkeypatch.setattr(
        OllamaClient,
        "list_models_detailed",
        lambda _self: [{"name": f"hf.co/{REPO}:UD-Q4_K_M", "size": 1, "details": {}}],
    )
    gateway.big_pulls.refused.add(large["model"])
    assert not any(local_models.is_big(q["model"]) for q in gateway.hub_files(REPO)["quants"])


def test_a_model_completed_with_a_shared_part_stays_with_ollama(gateway, monkeypatch):
    # Magnitude finds the parts of a model by the first one's name, and the last one has another
    # (see `model_hub._add_shared_part`).
    files(monkeypatch)
    runs_all(gateway)
    info = model_hub.hf_files(REPO)
    for quant in info["quants"]:
        quant.update({"shared": True, "files": [quant["files"][1], "ngram/Qwen4-ngram-Q8_0.gguf"]})
    quants = gateway.hub_files(REPO)["quants"]
    assert [q["model"] for q in quants] == [q["model"] for q in info["quants"]]


def on_the_hub(monkeypatch, about, *files):
    """One repository on Hugging Face: what it says about it, and its files."""

    def get(path, params=None):
        if path.endswith("/tree/main"):
            return [{"type": "file", "path": p, "size": int(s * GB)} for p, s in files]
        gguf = {"context_length": 262144, **about.get("gguf", {})}
        return {**about, "gguf": gguf, "siblings": [{"rfilename": p} for p, _ in files]}

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", get)


def test_a_repository_that_cannot_chat_says_so_when_it_is_opened(gateway, monkeypatch):
    # Found by its full name. Its files used to have a green "Runs well" and a "Recommended".
    runs_all(gateway)
    about = {"pipeline_tag": "text-to-speech", "gguf": {"architecture": "llama"}}
    on_the_hub(monkeypatch, about, ("orpheus-3b-Q4_K_M.gguf", 2), ("orpheus-3b-Q8_0.gguf", 4))
    info = gateway.hub_files("canopylabs/orpheus-3b-GGUF")
    assert "for speech or sound" in info["cannot_chat"]
    assert info["unsupported"] == info["cannot_chat"]  # a warning, and "Download anyway"
    assert info["recommended"] == "" and len(info["quants"]) == 2

    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "llama"}}
    on_the_hub(monkeypatch, about, ("Llama-3b-Q4_K_M.gguf", 2), ("Llama-3b-Q8_0.gguf", 4))
    info = gateway.hub_files("canopylabs/orpheus-3b-GGUF")
    assert (info["cannot_chat"], info["unsupported"]) == ("", "")
    assert info["recommended"] == "hf.co/canopylabs/orpheus-3b-GGUF:Q4_K_M"
    model_hub.clear_cache()


def test_a_kind_of_model_that_is_new_is_asked_about_when_it_is_opened(gateway, monkeypatch):
    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "dory2"}}
    on_the_hub(monkeypatch, about, ("Dory2.0-4B-Q4_K_M.gguf", 2))
    monkeypatch.setattr(OllamaClient, "version", lambda _self: (0, 40, 25))
    asked = []

    def probe(_client, kind):
        asked.append(kind)
        return False

    monkeypatch.setattr(ollama_support, "_probe", probe)
    info = gateway.hub_files("nvidia/Dory2.0-4B-GGUF")
    assert '"dory2"' in info["unsupported"] and not info["asking"]
    assert "dory2" in gateway.hub_files("nvidia/Dory2.0-4B-GGUF")["unsupported"]
    assert asked == ["dory2"]
    model_hub.clear_cache()


def test_a_frozen_ollama_keeps_nobody_from_seeing_the_files(gateway, monkeypatch):
    # It was asked for its version once for the kind of model and once for each file in an unusual
    # format, and each time half a minute was waited for that.
    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "dory2"}}
    on_the_hub(monkeypatch, about, ("Dory2.0-4B-NVFP4.gguf", 2), ("Dory2.0-4B-Q4_K_M.gguf", 2))
    awake = threading.Event()
    monkeypatch.setattr(OllamaClient, "version", lambda _self: awake.wait(20) and (0, 40, 25))
    began = time.monotonic()
    try:
        info = gateway.hub_files("nvidia/Dory2.0-4B-GGUF")
        assert time.monotonic() - began < 6
        assert len(info["quants"]) == 2 and info["unsupported"] == ""
        assert info["asking"]  # so the page asks again, and gets the rest when there is more
    finally:
        awake.set()
        model_hub.clear_cache()


def test_the_files_are_shown_when_nothing_else_is_known(gateway, monkeypatch):
    def get(path, params=None):
        if path.endswith("/tree/main"):
            return [{"type": "file", "path": "Llama-3b-Q4_K_M.gguf", "size": GB}]
        raise model_hub.HubError("Hugging Face returned an error (500).")

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", get)
    info = gateway.hub_files("a/Llama-3b-GGUF")
    assert [q["label"] for q in info["quants"]] == ["Q4_K_M"]
    assert "error" not in info and not info["cannot_chat"]
    model_hub.clear_cache()


def test_a_repository_is_opened_with_as_few_and_as_quick_questions_as_possible(monkeypatch):
    both = threading.Barrier(2, timeout=20)
    asked = []
    about = {
        "id": "a/Llama-3b-GGUF",
        "pipeline_tag": "text-generation",
        "gguf": {"architecture": "llama", "context_length": 8192},
        "siblings": [{"rfilename": "Llama-3b-Q4_K_M.gguf"}],
    }

    def get(path, params=None):
        asked.append(path)
        if path == "/models":
            return [about]
        both.wait()  # raises unless the other question is asked before this one is answered
        if path.endswith("/tree/main"):
            return [{"type": "file", "path": "Llama-3b-Q4_K_M.gguf", "size": 2 * GB}]
        return about

    monkeypatch.setattr(model_hub, "_hf_get", get)
    model_hub.clear_cache()
    info = model_hub.repository("a/Llama-3b-GGUF")
    assert (info["architecture"], info["context_length"], len(info["quants"])) == ("llama", 8192, 1)
    assert len(asked) == 2

    # Opened from a list, the list has said what kind of model it is.
    model_hub.clear_cache()
    asked.clear()
    both = threading.Barrier(1)
    model_hub.find("llama 3b")
    listed = len(asked)
    assert model_hub.repository("a/Llama-3b-GGUF") == info
    assert asked[listed:] == ["/models/a/Llama-3b-GGUF/tree/main"]
    model_hub.clear_cache()


def test_no_longer_a_conversation_is_counted_than_the_model_can_take(gateway, monkeypatch):
    # Phi 4 takes 16K at most, and Ollama gives it no more. With 32K counted, a file of 10 GB said
    # "it needs about 16 GB, more than your graphics card has room for".
    runs_all(gateway)
    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "phi3"}}
    fits = {}
    for longest in (16384, 131072):
        about["gguf"]["context_length"] = longest
        on_the_hub(monkeypatch, about, ("phi-4-Q5_K.gguf", 9.9))
        fits[longest] = gateway.hub_files("microsoft/phi-4-gguf")["quants"][0]["fit"]
    assert fits == {16384: "good", 131072: "slow"}
    model_hub.clear_cache()


def unreadable(monkeypatch, *formats):
    """An Ollama that can't open files in these formats."""
    why = "Ollama can't run this model yet: this file is in a format that your Ollama can't open."
    monkeypatch.setattr(
        ollama_support,
        "unreadable",
        lambda _client, model: why if ollama_support.format_of(model) in formats else "",
    )
    return why


def test_a_file_ollama_cannot_open_is_marked_and_never_suggested(gateway, monkeypatch):
    # prism-ml/Ternary-Bonsai-2-9B-gguf, one of the most used repositories of Dec 2026. The first
    # two said "Runs well", and the second had the "Recommended" on it.
    why = unreadable(monkeypatch, "PTQ1_0", "PQ2_0")
    runs_all(gateway)
    name = "Ternary-Bonsai-2-9B"
    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "qwen35"}}
    files = [
        (f"{name}-PTQ1_0.gguf", 1.95),
        (f"{name}-PQ2_0-MTP-Q8_0.gguf", 2.6),
        (f"{name}-Q2_0.gguf", 2.5),
    ]
    on_the_hub(monkeypatch, about, *files)
    info = gateway.hub_files("prism-ml/Ternary-Bonsai-2-9B-gguf")
    rows = {q["label"]: q for q in info["quants"]}
    for label in ("PTQ1_0", "PQ2_0-MTP-Q8_0"):
        assert rows[label]["unsupported"] == rows[label]["fit_note"] == why
        assert rows[label]["fit"] == "unknown"
    assert rows["Q2_0"]["fit"] == "good" and "unsupported" not in rows["Q2_0"]
    assert info["recommended"] == rows["Q2_0"]["model"] and info["unsupported"] == ""

    # Nothing else is there: the page warns, and offers to download it all the same.
    on_the_hub(monkeypatch, about, *files[:2])
    info = gateway.hub_files("prism-ml/Ternary-Bonsai-2-9B-gguf")
    assert info["unsupported"] == why and info["recommended"] == ""
    model_hub.clear_cache()


@pytest.fixture()
def roomy(monkeypatch):
    """The owner's computer: a mixture of experts of 50 GB runs well, and fits no card."""
    owner = hardware.Hardware(ram=63 * GB, gpu="Card", vram=16 * GB)
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: owner)


def test_magnitude_gets_no_file_in_a_format_it_has_never_heard_of(gateway, roomy, monkeypatch):
    # Ternary Bonsai 3.2 95B in PTQ1_0: 20 GB, a mixture of experts, larger than the card. The
    # click would have started Magnitude, been refused by it, and then failed in Ollama.
    unreadable(monkeypatch, "PTQ1_0", "NVFP4")
    runs_all(gateway)
    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "nemochonk"}}
    name = "Ternary-Bonsai-3.2-95B-A7B"
    on_the_hub(monkeypatch, about, (f"{name}-PTQ1_0.gguf", 19), (f"{name}-NVFP4.gguf", 50))
    info = gateway.hub_files("a/Ternary-Bonsai-3.2-95B-A7B-GGUF")
    first, second = info["quants"]
    assert not local_models.is_big(first["model"]) and first["fit"] == "unknown"
    # This one it reads, though an older Ollama doesn't.
    assert local_models.is_big(second["model"]) and second["fit"] == "good"
    assert "unsupported" not in second and info["recommended"] == second["model"]
    model_hub.clear_cache()


def test_bigger_models_are_suggested_beside_the_rest(gateway, engine, roomy):
    picks = gateway.model_recommendations()["picks"]
    assert picks[0]["role"] == "best"
    big = [p for p in picks if p["role"] == "big"]
    assert big and all(p["model"].startswith("magnitude:hf:") for p in big)
    assert all(p["fit"] == "good" and p["fit_note"] and p["why"] for p in picks)
    # What the person gets and waits for.
    assert all("Larger than your graphics card" in p["why"] for p in big)
    # "This is Mistral 5 Nano, as its makers call it on Hugging Face": who calls which one what?
    told = {p["title"]: p["desc"] for p in big}
    assert told["Mistral 5 Nano 95B"].startswith("Also called Mistral 5 Nano. ")
    # Its own suggestions win once it has some, without the ones that fit the card anyway.
    engine.suggested = [
        {"id": "hf:a/b/small.gguf", "name": "Small", "size": 2 * GB, "desc": ""},
        {"id": "hf:a/b/large.gguf", "name": "Large", "size": 36 * GB, "desc": "", "speed": 161.0},
        {"id": "hf:a/b/slow.gguf", "name": "Slow", "size": 60 * GB, "desc": ""},
        {"id": "hf:a/b/huge.gguf", "name": "Huge", "size": 240 * GB, "desc": ""},
    ]
    big = [p for p in gateway.model_recommendations()["picks"] if p["role"] == "big"]
    assert [p["title"] for p in big] == ["Large"]
    # "Up to 161 tokens a second" stood there, and it wrote 58 (Mete's PC).
    assert "speed" not in big[0]


def test_no_model_is_suggested_twice_or_when_it_is_here(gateway, engine, roomy):
    # Qwen 4 led the list for Ollama, stood in it once more for Magnitude, and was installed.
    def suggested():
        answer = gateway.model_recommendations()
        names = [model_hub.identity(p.get("title") or p["model"]) for p in answer["picks"]]
        assert len(set(names)) == len(names)
        assert len([p for p in answer["picks"] if p["role"] == "big"]) <= 2
        return names, answer["best_installed"]

    names, best = suggested()
    assert ("qwen4", "35b") in names and best == ""
    engine.shown = [row()]
    names, best = suggested()
    assert names and ("qwen4", "35b") not in names and best == BIG
    engine.shown = [row("hf:a/Mistral-5-Nano-95B-A7B-GGUF/x-Q4_K_M.gguf")]
    names, _ = suggested()
    assert ("qwen4", "35b") in names and ("mistral5nano", "95b") not in names


def test_the_library_names_the_file_of_a_model_that_runs_well_here(gateway, engine, monkeypatch):
    # "Runs well, about 53.4 GB" on the first tab, "Runs slowly, about 58 GB" in the library: two
    # files of Mistral 5 Nano, and nothing said so.
    def nano(ram: int) -> dict:
        machine = hardware.Hardware(ram=ram * GB, vram=16 * GB)
        monkeypatch.setattr(hardware, "detect", lambda: machine)
        (row,) = gateway.library_search("mistral 5 nano")["results"]
        return row

    row = nano(63)
    assert row["fits"] == {"95b-a7b": "slow"} and row["best"] == ""
    better = row["better"]["95b-a7b"]
    assert better["model"].startswith("magnitude:hf:unsloth/NemoChonk-Nano-95B-A7B")
    assert better["fit"] == "good" and better["size"] < row["about"]["95b-a7b"]
    assert nano(128)["better"] == {}  # there Ollama's own runs well
    # With less memory Ollama's is too big, and Magnitude's comes partly off the disk.
    less = nano(32)
    assert less["fits"] == {"95b-a7b": "no"} and less["better"]["95b-a7b"]["fit"] == "slow"
    # Whoever has the one has the other, under the name its makers gave it on Hugging Face.
    assert row["identities"]["95b-a7b"] == model_hub.which_model(better["model"])


def test_a_slow_ollama_does_not_hold_up_the_suggestions(gateway, engine, monkeypatch):
    asked = threading.Event()
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: asked.wait(20) and [])
    try:
        started = time.monotonic()
        assert gateway.model_recommendations()["picks"]
        assert time.monotonic() - started < 5
    finally:
        asked.set()


def test_a_small_computer_is_not_offered_what_it_cannot_run(engine):
    assert local_models.big_picks(hardware.Hardware(ram=8 * GB)) == []


# -- one list ----------------------------------------------------------------


def test_both_engines_share_the_installed_list_and_the_menu(gateway, engine):
    engine.shown = [
        row(),
        # Magnitude also finds the files in Ollama's folder.
        row("local:qwen3-8b:ab12", name="qwen3:8b", external=True, found_in="Ollama"),
        row("local:mine:cd34", name="mine", external=True, found_in="LMStudio"),
        row("hf:a/b/half.gguf", "downloading"),
    ]
    rows = {m["name"]: m for m in gateway.installed_models()["models"]}
    assert list(rows) == [BIG, "magnitude:local:mine:cd34", "qwen3:8b"]
    assert rows[BIG]["title"] == f"{REPO}:UD-Q4_K_M" and rows[BIG]["params"] == "35B"
    assert rows["magnitude:local:mine:cd34"]["external"]
    # What the search results go by, to say of a model that it is here already.
    assert [m["identity"] for m in rows.values()] == ["qwen4 35b", "mine", "qwen3 8b"]
    (group,) = gateway.model_catalog()["groups"]
    assert group["id"] == "local" and [m["spec"] for m in group["models"]] == list(rows)
    named = group["models"][0]
    # The same words a Hugging Face model in Ollama gets.
    assert (named["name"], named["owner"], named["source"]) == (
        "Qwen4 35B A3B",
        "unsloth",
        "huggingface",
    )


def test_the_menus_list_knows_how_many_are_installed(gateway, engine, monkeypatch):
    # The number beside "Installed" came a moment after the window, and moved its tabs aside under
    # the pointer. The page has the menu's list long before.
    engine.shown = [row()]
    here = gateway.installed_models()["models"]
    assert gateway.model_catalog()["installed"] == len(here) == 2

    def down(_self):
        raise OllamaUnreachableError("Ollama isn't running.")

    # What Ollama had earlier is only a guess, and the list itself will not show it.
    monkeypatch.setattr(OllamaClient, "list_models_detailed", down)
    assert gateway.model_catalog()["installed"] is None


def test_ollamas_files_are_not_models_of_magnitudes_until_ollama_has_answered(
    gateway, engine, monkeypatch
):
    # Started with the computer, Cagentic is there before Ollama is. Magnitude lists the files in
    # Ollama's folder too: they were offered as models of its own until Ollama had answered, and
    # one chosen in that moment was "Not installed" afterwards.
    def off(_self):
        raise OllamaUnreachableError("Ollama isn't running.")

    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    monkeypatch.setattr(OllamaClient, "list_models_detailed", off)
    monkeypatch.setattr(desktop, "ollama_is_missing", lambda _host: False)
    copy = row("local:gemma4-4b:ab12", name="gemma4:4b", external=True, found_in="Ollama")
    engine.shown = [row(), copy]

    def offered():
        found = {m["spec"] for g in gateway.model_catalog()["groups"] for m in g["models"]}
        return found - {gateway._model_spec}

    assert offered() == {BIG}
    # Without an Ollama on this computer nobody else will list them, and Magnitude can run them.
    monkeypatch.setattr(desktop, "ollama_is_missing", lambda _host: True)
    assert offered() == {BIG, "magnitude:local:gemma4-4b:ab12"}


def test_a_chosen_big_model_is_called_gone_only_on_an_answer(gateway, engine, monkeypatch):
    def missing():
        return [
            m["missing"]
            for g in gateway.model_catalog()["groups"]
            for m in g["models"]
            if m["spec"] == BIG
        ]

    gateway._model_spec = BIG
    engine.shown = [row()]
    assert missing() == [False]
    engine.shown = []  # it answers, and no longer has it
    assert missing() == [True]
    # Just started, it lists only part of its models; what it had before stands in.
    monkeypatch.setattr(engine, "known_models", lambda: [row()])
    assert missing() == [False]
    monkeypatch.setattr(engine, "known_models", lambda: [])
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    assert missing() == [False]
    monkeypatch.setattr(magnitude, "executable", lambda: None)  # uninstalled, models and all
    assert missing() == [True]


def test_what_magnitude_runs_is_judged_as_what_it_was_downloaded_for(gateway, engine, roomy):
    # Inkling 2 Mini is a mixture of experts and its name doesn't say so. The search called it
    # "Runs well" and gave it to Magnitude; once it was here, every list called it slow.
    repo = "unsloth/Inkling-2-Mini-GGUF"
    ours, theirs = f"hf:{repo}/Inkling-2-Mini-UD-Q8_K_XL.gguf", "local:mine:cd34"
    engine.shown = [
        row(ours, name="Inkling 2 Mini", size=28 * GB, params=0),
        # A file of another program's can be of any kind, so only its name tells.
        row(theirs, name="mine", size=28 * GB, params=0, external=True, found_in="LMStudio"),
    ]
    computer = hardware.detect()
    searched = hardware.verdict(computer, 28 * GB, name=repo, architecture="inkling2_loop")
    listed = {m["name"]: m["fit"] for m in gateway.installed_models()["models"]}
    offered = {m["spec"]: m["fit"] for m in gateway.model_catalog()["groups"][0]["models"]}
    assert listed[f"magnitude:{ours}"] == offered[f"magnitude:{ours}"] == searched["fit"] == "good"
    assert listed[f"magnitude:{theirs}"] == offered[f"magnitude:{theirs}"] == "slow"


def test_the_size_of_a_model_comes_from_its_name_when_magnitude_does_not_say(engine):
    engine.shown = [row("hf:LiquidAI/LFM2.5-8B-A1B-GGUF/x-Q4_0.gguf", params=0)]
    assert local_models.installed(set())[0]["params"] == "8B"


def test_ollama_being_down_does_not_hide_the_other_models(gateway, engine, monkeypatch):
    def down(_self):
        raise RuntimeError("no")

    monkeypatch.setattr(OllamaClient, "list_models_detailed", down)
    engine.shown = [row()]
    result = gateway.installed_models()
    assert not result["available"] and [m["name"] for m in result["models"]] == [BIG]


# -- one set of actions ------------------------------------------------------


def test_a_download_moves_to_ready_in_the_shared_bar(gateway, engine):
    engine.shown = [coming(3)]
    entry, status = gateway.start_pull(BIG, "Qwen4")
    assert status == 200 and entry["pull"]["label"] == "Qwen4"
    until(lambda: pull(gateway, "running")["completed"] == 3)
    assert gateway.is_busy()  # a restart would cut it off
    # Once every byte is here it says "0 of 0", and the bar used to follow it back to nothing.
    engine.shown = [row(state="downloading", stage="publishing", completed=0, total=0)]
    until(lambda: pull(gateway, "running")["status"] == "Downloaded. Checking the files…")
    assert pull(gateway, "running")["completed"] == 9
    engine.shown = [row(tuning=True)]
    until(lambda: pull(gateway, "running")["status"] == "Downloaded. Making sure it runs…")
    engine.shown = [row()]
    done = pull(gateway, "done")
    assert (done["status"], done["completed"], done["total"]) == ("Ready to use", 9, 9)
    assert not gateway.is_busy() and engine.asked == [("pull", BIG_ID)] and not engine.noted
    assert gateway.dismiss_pull(BIG) == {"pulls": []}


def test_the_first_model_is_chosen_whichever_engine_it_is_for(gateway, engine):
    gateway._model_spec = ""
    engine.shown = [coming(3)]
    gateway.start_pull(BIG)
    until(lambda: pull(gateway, "running")["completed"])
    engine.shown = [row()]
    pull(gateway, "done")
    assert gateway._model_spec == BIG


def test_a_download_too_big_after_all_says_so(gateway, engine):
    engine.shown = [coming(3)]
    gateway.start_pull(BIG)
    until(lambda: pull(gateway, "running")["completed"])
    engine.shown = [row(fit="no")]
    done = pull(gateway, "done")
    assert done["status"] == "Downloaded, but Magnitude can't run it"
    assert done["warning"] == "It needs more memory than this computer has."


def test_a_model_that_is_here_is_not_downloaded_again(gateway, engine):
    engine.shown = [row()]
    gateway.start_pull(BIG)
    assert pull(gateway, "done")["status"] == "Already on this computer"
    assert engine.asked == []


def test_nothing_is_installed_before_a_yes(gateway, engine, monkeypatch):
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    result, status = gateway.start_pull(BIG)
    assert status == 200 and result["needs_setup"] and result["pulls"] == []
    assert engine.installed == 0 and engine.asked == []
    engine.shown = [row()]
    gateway.start_pull(BIG, setup=True)
    pull(gateway, "done")
    assert engine.installed == 1


def test_a_cancelled_download_is_thrown_away_in_magnitude_too(gateway, engine):
    engine.shown = [coming(3)]
    gateway.start_pull(BIG)
    until(lambda: engine.asked)
    assert gateway.cancel_pull(BIG)["pulls"][0]["state"] == "cancelled"
    until(lambda: engine.thrown_away == [BIG_ID])


def test_a_cancel_during_the_setup_downloads_nothing(gateway, engine, monkeypatch):
    held, inside = threading.Event(), threading.Event()
    others = threading.enumerate()  # what a test before this one may have left
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    monkeypatch.setattr(engine, "install", lambda _wanted: (inside.set(), held.wait(5)))
    gateway.start_pull(BIG, setup=True)
    assert inside.wait(5)
    gateway.cancel_pull(BIG)
    held.set()
    until(
        lambda: (
            not [t for t in threading.enumerate() if t.name == "cagentic-pull" and t not in others]
        )
    )
    assert engine.asked == []


def test_a_download_waits_out_a_night_without_internet(gateway, engine):
    # Magnitude gives up after half a minute without a line, and Cagentic did after the fourth
    # time: four short breaks in a night deleted 30 GB.
    engine.shown = [coming(3)]
    gateway.start_pull(BIG)
    until(lambda: pull(gateway, "running")["completed"] == 3)
    engine.shown = [failing("NetworkUnavailable")]
    until(lambda: engine.asked.count(("pull", BIG_ID)) > 8)
    waiting = pull(gateway, "running")
    assert waiting["waiting"] and waiting["completed"] == 3  # what is here stays on the bar
    assert waiting["status"].startswith("Hugging Face can't be reached.")
    assert "goes on as soon as it can" in waiting["status"]
    engine.shown = [coming(3)]  # it is asked again, and says what is here: nothing new yet
    until(lambda: engine.asked[-1] == ("pull", BIG_ID))
    engine.shown = [coming(5)]
    until(lambda: not pull(gateway, "running")["waiting"])
    engine.shown = [row()]
    assert pull(gateway, "done")["status"] == "Ready to use"
    assert engine.thrown_away == []


@pytest.mark.parametrize(
    ("failure", "says", "can_retry"),
    [
        (failing("SourceUnavailable"), "Hugging Face doesn't have this file any more.", False),
        (
            failing("InsufficientDiskSpace", requiredBytes=36e9, availableBytes=12e9),
            "This download needs 36 GB of disk space, and the drive Magnitude saves models on "
            "has 12 GB free.",
            True,
        ),
        (failing("HuggingFaceAccessRequired"), "Hugging Face won't hand over this model", True),
        (failing("CorruptDownload"), "A downloaded piece was damaged.", True),
    ],
)
def test_what_waiting_cannot_mend_ends_the_download_with_the_reason(
    gateway, engine, failure, says, can_retry
):
    engine.shown = [failure]
    gateway.start_pull(BIG)
    failed = pull(gateway, "error")
    assert failed["error"].startswith(says) and failed["can_retry"] is can_retry
    until(lambda: engine.thrown_away == [BIG_ID])


def test_a_drive_that_fills_up_half_way_says_what_the_next_try_needs(gateway, engine):
    """Magnitude names the rest at that moment, and what had arrived is removed: "needs 99 MB" was
    followed by a try that needs all 229 of them, and that has more room by what is gone."""
    engine.shown = [coming(130_000_000, 229_000_000)]
    gateway.start_pull(BIG)
    until(lambda: pull(gateway, "running")["completed"] == 130_000_000)
    engine.shown = [failing("InsufficientDiskSpace", requiredBytes=99e6, availableBytes=45e6)]
    said = pull(gateway, "error")["error"]
    assert said.startswith("This download needs 229 MB of disk space, and the drive Magnitude")
    assert "has 175 MB free." in said


def test_a_download_goes_on_when_magnitude_was_gone_in_the_middle(gateway, engine):
    engine.shown = [coming(3)]
    gateway.start_pull(BIG)
    until(lambda: pull(gateway, "running")["completed"] == 3)
    answer = engine.rows
    engine.rows = lambda: answer() if engine.alive else []
    engine.alive = False
    until(lambda: engine.started)  # and is asked again
    until(lambda: engine.asked == [("pull", BIG_ID)] * 2)
    engine.shown = [row()]
    pull(gateway, "done")
    assert engine.thrown_away == []


def test_the_speed_is_shown_however_seldom_magnitude_is_asked(engine, monkeypatch):
    # Each look at Magnitude is a process, which takes a slow computer more than a second. The
    # speed came and went between two of them, or never came.
    now = [1000.0]
    monkeypatch.setattr(local_models.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(Engine, "looked", property(lambda _self: now[0] // 4 * 4))
    meter = pull_progress.Meter(local_models._as_of)
    meter.count(0)
    seen = []
    for _ in range(40):
        now[0] += 1
        meter.count(int(engine.looked - 1000) * 10**6)  # a megabyte a second
        seen.append(meter.figures(int(engine.looked - 1000) * 10**6, 10**9))
    assert all(f["rate"] == 10**6 and f["stalled"] == 0 for f in seen[8:])


def test_a_download_somebody_stopped_in_magnitude_is_not_started_again(gateway, engine):
    engine.shown = [coming(3)]
    gateway.start_pull(BIG)
    until(lambda: pull(gateway, "running")["completed"] == 3)
    engine.shown = []
    assert pull(gateway, "error")["error"].startswith("The download was stopped in Magnitude.")
    assert engine.asked == [("pull", BIG_ID)]


def test_a_name_somebody_typed_is_the_model_in_the_list(gateway, engine, monkeypatch):
    # Magnitude takes "owner/repo:size" too, but lists the model under its id. The download was
    # looked for under the typed name, "stopped", and went on behind the page's back.
    files(monkeypatch)
    engine.shown = [coming(3)]
    started, status = gateway.start_pull(f"magnitude:{REPO}:ud-q4_k_m")
    assert status == 200 and started["pull"]["model"] == BIG
    until(lambda: engine.asked == [("pull", BIG_ID)])
    assert gateway.start_pull(f"magnitude:https://huggingface.co/{REPO}")[0]["pull"]["model"] == BIG
    said, status = gateway.start_pull(f"magnitude:{REPO}:Q3_K")
    assert status == 400 and said["error"].startswith("That size isn't in this repository.")
    assert gateway.start_pull("magnitude:--force")[1] == 400
    gateway.cancel_pull(BIG)


def test_quitting_ends_a_big_download_and_the_next_start_says_so(gateway, engine, monkeypatch):
    engine.shown = [coming(3 * GB, 9 * GB)]
    gateway.start_pull(BIG, "Qwen4")
    until(lambda: pull(gateway, "running")["completed"])
    assert gateway.quit_warning().startswith("Qwen4 35B A3B is still downloading: 33%")
    gateway.big_pulls.stop()
    assert engine.thrown_away == [BIG_ID]
    for sign in pull_records._signs.values():  # the process ends
        sign.close()
    monkeypatch.setattr(pull_records, "_signs", {})
    later = local_models.Downloads(closes="Cagentic")
    later.recall()
    (left,) = later.list()
    assert (left["model"], left["label"], left["state"]) == (BIG, "Qwen4", "error")
    assert left["interrupted"] and left["error"] == (
        "This download didn't finish, because Cagentic was closed. What had arrived was removed, "
        "so a retry starts over."
    )


def test_after_a_crash_the_row_says_when_the_half_model_is_gone(engine):
    records = pull_records.Records("Cagentic", table="magnitude_downloads")
    records.begin(model_hub.pull_key(BIG), BIG, "Qwen4")
    engine.note(BIG_ID)
    for sign in pull_records._signs.values():
        sign.close()
    pull_records._signs.clear()
    later = local_models.Downloads(closes="Cagentic")
    later.recall()
    assert later.list()[0]["error"].endswith("What had arrived is being removed.")
    later.clear_interrupted()
    gone = "was closed. What had arrived was removed, so a retry starts over."
    assert later.list()[0]["error"].endswith(gone)
    # It stays noted until Magnitude runs again, and each start until then said it once more.
    for _start in range(2):
        later = local_models.Downloads(closes="Cagentic")
        later.recall()
        later.clear_interrupted()
        assert later.list()[0]["error"].endswith(gone)


def test_a_model_magnitude_refuses_goes_to_ollama_if_it_can_run_there(gateway, engine, monkeypatch):
    files(monkeypatch)
    started = []
    monkeypatch.setattr(gateway.pulls, "start", lambda model, label: started.append((model, label)))
    engine.refuse = magnitude.MagnitudeRefused("It needs 9 GB more memory.")
    gateway.start_pull(BIG, "Qwen4")  # 30 GB is slow in Ollama here, but it runs
    until(lambda: started)
    until(lambda: not gateway.list_pulls())
    assert started == [(f"hf.co/{REPO}:UD-Q4_K_M", "Qwen4")]
    large = BIG.replace("Q4_K_M", "Q8_0")
    gateway.start_pull(large)
    assert pull(gateway, "error", large)["error"] == "It needs 9 GB more memory."
    assert len(started) == 1


def test_a_refused_model_goes_to_ollama_also_when_its_name_hides_its_kind(
    gateway, engine, monkeypatch
):
    """Magnitude only gets mixtures of experts. Judged as an ordinary model, one whose name doesn't
    say so was too big for Ollama: the download ended with Magnitude's no."""
    repo, path = "ggml-org/gpt-oss-120b-GGUF", "gpt-oss-120b-Q3_K_M.gguf"
    quant = {"quant": "Q3_K_M", "size": 36 * GB, "files": [path], "downloadable": True}
    listing = {"repo": repo, "quants": [{**quant, "model": f"hf.co/{repo}:Q3_K_M"}]}
    monkeypatch.setattr(model_hub, "hf_files", lambda _repo: listing)
    started = []
    monkeypatch.setattr(gateway.pulls, "start", lambda model, label: started.append(model))
    engine.refuse = magnitude.MagnitudeRefused("It can't be read.")
    gateway.start_pull(f"magnitude:hf:{repo}/{path}", "GPT-OSS")
    until(lambda: started or not gateway.list_pulls() or gateway.list_pulls()[0]["error"])
    assert started == [f"hf.co/{repo}:Q3_K_M"]


def test_load_and_unload_are_the_same_buttons(gateway, engine, monkeypatch):
    engine.shown = [row()]
    status, code = gateway.load_model(BIG)
    assert code == 200 and status["big"]
    assert [(m["name"], m["state"]) for m in status["models"]] == [(BIG, "loading")]
    until(lambda: ("load", BIG_ID) in engine.asked)
    engine.shown = [row(state="loaded", memory=20 * GB)]
    (loaded,) = gateway.memory_status()["models"]
    assert (loaded["size"], loaded["cpu_percent"]) == (20 * GB, 25)
    assert gateway.unload_model("", everything=True)[1] == 200
    until(lambda: engine.asked[-1] == ("stop", BIG_ID))


def test_a_big_model_reads_ahead_once_it_is_in_memory(gateway, engine, monkeypatch):
    read = []
    monkeypatch.setattr(MagnitudeClient, "read_ahead", lambda _s, **request: read.append(request))
    engine.shown = [row()]
    assert "error" not in gateway.set_model(BIG)

    def ahead() -> int:
        gateway.read_ahead(gateway._open)
        until(lambda: gateway._ahead._call is None)
        return len(read)

    assert ahead() == 0 and not engine.asked  # nothing is loaded for it
    engine.shown = [row(state="loaded", memory=20 * GB)]
    assert ahead() == 1
    assert read[0]["model"] == BIG_ID
    assert [m["role"] for m in read[0]["messages"]] == ["system", "user"]


class Slow:
    """Magnitude's memory where each command takes its time, as each is a process."""

    def __init__(self, engine, monkeypatch, state="installed", takes=0.3):
        self.engine, self.takes = engine, takes
        self.goes = True  # does what it is told
        self.set(state)
        monkeypatch.setattr(engine, "act", self.act)

    def set(self, state):
        self.engine.shown = [row(state=state, memory=20 * GB)]

    def act(self, action, model, wanted=None):
        self.engine.asked.append((action, model))
        time.sleep(self.takes)
        if self.goes:
            self.set({"load": "loading", "stop": "installed"}[action])


def _big_row(gateway):
    return next((m for m in gateway.memory_status()["models"] if m["name"] == BIG), None)


def test_a_click_on_load_or_unload_is_answered_at_once(gateway, engine, monkeypatch):
    # Each waited for a process or two of Magnitude's: 4 s for "Unload" on a busy computer.
    slow = Slow(engine, monkeypatch, takes=1.0)
    monkeypatch.setattr(engine, "known_models", lambda: [row()])
    began = time.monotonic()
    (told,) = gateway.load_model(BIG)[0]["models"]
    assert (told["state"], told["file_size"], told["since"]) == ("loading", 35 * GB, 0)
    until(lambda: engine.shown[0]["state"] == "loading")
    slow.set("loaded")
    until(lambda: _big_row(gateway)["state"] == "loaded")
    clicked = time.monotonic()
    status, code = gateway.unload_model(BIG)
    assert code == 200 and time.monotonic() - clicked < 0.5 and clicked - began > 0.9
    assert [(m["state"], m["size"]) for m in status["models"]] == [("unloading", 20 * GB)]
    until(lambda: _big_row(gateway) is None)
    assert engine.asked == [("load", BIG_ID), ("stop", BIG_ID)]


def test_a_load_says_when_it_starts_magnitude_first(gateway, engine, monkeypatch):
    engine.alive, up = False, threading.Event()
    monkeypatch.setattr(
        engine, "ensure", lambda: up.wait(5) and setattr(engine, "alive", 1) is None
    )
    gateway.load_model(BIG)
    until(lambda: _big_row(gateway)["waits_for"] == "engine")
    up.set()
    until(lambda: engine.asked == [("load", BIG_ID)])
    assert _big_row(gateway)["waits_for"] == ""


def test_a_load_names_each_of_its_steps_once(gateway, engine, ollamas, monkeypatch):
    # "Starting Magnitude", "Making room in memory", "Starting Magnitude": it was said to start while
    # the load was still looking at what Ollama holds, and once more when it did start.
    engine.alive, leave, up = False, threading.Event(), threading.Event()
    monkeypatch.setattr(
        engine, "ensure", lambda: up.wait(5) and setattr(engine, "alive", 1) is None
    )
    free = OllamaClient.unload
    monkeypatch.setattr(OllamaClient, "unload", lambda *a, **k: leave.wait(5) and free(*a, **k))
    said = []

    def step():
        now = (gateway.big_memory._ops.get(BIG_ID) or {}).get("waits_for", "")
        if said[-1:] != [now]:
            said.append(now)
        return now

    gateway.load_model(BIG)
    until(lambda: step() == "room")
    leave.set()
    until(lambda: step() == "engine")
    up.set()
    until(lambda: step() == "" and engine.asked)
    assert said in (["", "room", "engine", ""], ["room", "engine", ""])


def test_a_load_that_is_called_off_stops_and_leaves_no_row(gateway, engine, monkeypatch):
    # The row came back as "loading" until Magnitude had heard of it, and a message that waits
    # for the model takes a row that is gone for "cancelled in the menu".
    slow = Slow(engine, monkeypatch)
    gateway.load_model(BIG)
    until(lambda: engine.shown[0]["state"] == "loading")
    assert gateway.unload_model(BIG)[0]["models"] == []
    seen = []
    until(lambda: seen.append(_big_row(gateway)) or engine.shown[0]["state"] == "installed")
    assert seen and not any(seen)
    slow.goes = False
    time.sleep(0.4)
    assert engine.asked == [("load", BIG_ID), ("stop", BIG_ID)]


def test_a_load_called_off_before_magnitude_heard_of_it_never_begins(gateway, engine, monkeypatch):
    engine.shown, engine.alive, up = [row()], False, threading.Event()
    monkeypatch.setattr(engine, "ensure", lambda: up.wait(5))
    gateway.load_model(BIG)
    until(lambda: _big_row(gateway)["waits_for"] == "engine")
    assert gateway.unload_model(BIG)[0]["models"] == []
    up.set()
    until(lambda: not gateway.big_memory._ops)
    assert engine.asked == []


def test_the_last_click_counts_however_quick_they_come(gateway, engine, monkeypatch):
    # The commands overtook each other: "stop" for the first load ended the second one.
    Slow(engine, monkeypatch)
    for click in (gateway.load_model, gateway.unload_model, gateway.load_model):
        click(BIG)
        time.sleep(0.05)
    until(lambda: not gateway.big_memory._ops[BIG_ID]["before"])
    assert _big_row(gateway)["state"] == "loading" == engine.shown[0]["state"]
    assert engine.asked[-1] == ("load", BIG_ID)
    gateway.unload_model(BIG)
    gateway.load_model(BIG)
    gateway.unload_model(BIG)
    until(lambda: engine.shown[0]["state"] == "installed" and not gateway.big_memory._ops)
    assert _big_row(gateway) is None


def test_unload_waits_for_the_reply_that_is_being_written(gateway, engine, monkeypatch):
    # It cut the answer off in the middle.
    Slow(engine, monkeypatch, "loaded", takes=0)
    assert "error" not in gateway.set_model(BIG)
    gateway._begin_reply(lambda *a: None)
    gateway.unload_model(BIG)
    until(lambda: _big_row(gateway)["waits_for"] == "reply")
    assert _big_row(gateway)["state"] == "unloading" and engine.asked == []
    gateway._end_reply()
    until(lambda: _big_row(gateway) is None)


def test_a_load_says_that_it_waits_for_magnitudes_other_model(gateway, engine, monkeypatch):
    # Magnitude lets a model finish its answer before it brings in the next one, 167 s measured,
    # and takes the order only then. "Loading … into memory" stood there all that time.
    other = "hf:unsloth/Other-8B-A1B-GGUF/Other-8B-A1B-Q4_K_M.gguf"
    over = threading.Event()

    def act(action, model, wanted=None):
        engine.asked.append((action, model))
        while action == "load" and wanted() and not over.wait(0.01):
            pass

    monkeypatch.setattr(engine, "act", act)
    engine.shown = [row(), row(other, state="loaded")]
    assert "error" not in gateway.set_model(f"magnitude:{other}")
    gateway._begin_reply(lambda *a: None)
    gateway.load_model(BIG)
    until(lambda: _big_row(gateway)["waits_for"] == "reply")
    gateway._end_reply()
    until(lambda: engine.asked == [("load", BIG_ID)])
    engine.shown[1]["state"] = "unloading"  # what it says from then on
    assert _big_row(gateway)["waits_for"] == "room"
    engine.shown = [row(state="loading")]
    assert _big_row(gateway)["waits_for"] == ""

    engine.shown = [row(), row(other, state="unloading")]
    gateway.unload_model(BIG)  # and it can be called off before Magnitude has taken the order
    until(lambda: engine.asked[-1] == ("stop", BIG_ID) and not gateway.big_memory._ops)
    assert not over.is_set()


def test_a_load_called_off_during_a_reply_leaves_the_model_that_writes_it(gateway, engine):
    # Magnitude had taken the order: it let the reply end, and then threw its model out for one
    # that nobody wanted any more.
    other = "hf:unsloth/Other-8B-A1B-GGUF/Other-8B-A1B-Q4_K_M.gguf"
    engine.shown = [row(), row(other, state="loaded")]
    assert "error" not in gateway.set_model(f"magnitude:{other}")
    gateway._begin_reply(lambda *a: None)
    gateway.load_model(BIG)
    until(lambda: _big_row(gateway)["waits_for"] == "reply")
    time.sleep(0.4)
    assert engine.asked == []
    gateway.unload_model(BIG)
    assert _big_row(gateway) is None
    gateway._end_reply()
    until(lambda: not gateway.big_memory._ops)
    time.sleep(0.4)
    assert engine.asked == []


def test_a_model_that_magnitude_does_not_free_says_so(gateway, engine, monkeypatch):
    monkeypatch.setattr(local_models.Memory, "GONE_WITHIN", 0.05)
    Slow(engine, monkeypatch, "loaded", takes=0).goes = False
    gateway.unload_model(BIG)
    kept = until(lambda: (_big_row(gateway) or {}).get("error") and _big_row(gateway))
    assert kept["state"] == "loaded" and kept["error"].startswith("Magnitude didn't free")


def test_a_load_that_fails_says_why_on_its_row(gateway, engine, monkeypatch):
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.0)
    engine.shown = [row(error="Not enough memory.")]
    gateway.load_model(BIG)
    failed = until(
        lambda: next((m for m in gateway.memory_status()["models"] if m["state"] == "error"), None)
    )
    assert failed["error"] == "Not enough memory."
    # A load of 35 GB fails after minutes, when nobody looks any more.
    op = gateway.big_memory._ops[BIG_ID]
    op["since"] -= 20 * 60
    assert _big_row(gateway)["state"] == "error"
    # Something else loaded it since. Its old error must not come back once it is freed again.
    engine.shown = [row(state="loaded")]
    assert (_big_row(gateway)["state"], _big_row(gateway)["error"]) == ("loaded", "")
    engine.shown = [row()]
    assert _big_row(gateway) is None


def test_a_load_that_magnitude_did_not_survive_ends_and_says_so(gateway, engine, monkeypatch):
    # A program that is gone lists nothing, so nothing ever ended the row: "Loading" for good, and
    # a message that waited for the model with it.
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.05)
    engine.shown = [row(state="loading")]
    gateway.load_model(BIG)
    until(lambda: gateway.big_memory._ops[BIG_ID]["state"] == "watched")
    assert _big_row(gateway)["state"] == "loading"
    engine.shown, engine.alive = [], False
    failed = until(lambda: _big_row(gateway)["state"] == "error" and _big_row(gateway))
    assert failed["error"].startswith("Magnitude closed while it was loading this model")
    engine.shown, engine.alive = [row()], True  # and it stays when Magnitude is back
    assert _big_row(gateway)["error"] == failed["error"]


def test_a_load_keeps_its_row_until_magnitude_has_been_asked_again(gateway, engine, monkeypatch):
    # Its list is a process that takes seconds while a big model comes off the disk. The one from
    # before the load stands in until then, and says "installed": the row was dropped for that, and
    # the button said "Load" while the model was loading.
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.05)
    engine.shown = [row()]
    late = [True]
    monkeypatch.setattr(engine, "look", lambda _wait: Answer(1, engine.rows(), None, late[0]))
    gateway.load_model(BIG)
    until(lambda: gateway.big_memory._ops[BIG_ID]["state"] == "watched")
    time.sleep(0.1)
    assert _big_row(gateway)["state"] == "loading"
    late[0] = False  # asked since, and it isn't loading at all: somebody else has ended that
    assert _big_row(gateway) is None


@pytest.mark.parametrize("listed", ["as one to download", "not at all"])
def test_a_load_of_a_model_whose_files_are_gone_ends(gateway, engine, monkeypatch, listed):
    # Deleted by hand. 0.3.51 takes the order to load all the same, and then lists the model as one
    # that could be downloaded, or no more: "Loading" stood there for ever, over a waiting message.
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.05)
    monkeypatch.setattr(local_models.Memory, "LOST", 0.3)
    engine.shown = [row()]
    gateway.load_model(BIG)
    until(lambda: gateway.big_memory._ops[BIG_ID]["state"] == "watched")
    other = row("hf:unsloth/Other-GGUF/Other-Q4_K_M.gguf")
    engine.shown = [other, row(state="available")] if listed == "as one to download" else [other]
    failed = until(lambda: _big_row(gateway)["state"] == "error" and _big_row(gateway))
    assert failed["error"].startswith("This model isn't installed. Download it")
    assert failed["code"] == "not_installed"


def test_a_big_model_deleted_while_it_loads_did_not_fail_to_load(gateway, engine, monkeypatch):
    # Its load was left to end by itself: "couldn't be loaded. This model isn't installed. Download
    # it", about a model that somebody had just deleted. An Ollama model is freed first.
    engine.shown = [row()]
    act, began = engine.act, threading.Event()

    def load(action, model, wanted=None):
        act(action, model, wanted)
        if action == "load":
            began.set()
            until(lambda: not engine.shown)
            raise ModelMissingError("This model isn't installed.")

    monkeypatch.setattr(engine, "act", load)
    gateway.load_model(BIG)
    assert began.wait(5)
    assert gateway.delete_local_model(BIG)[1] == 200
    until(lambda: not gateway.big_memory._ops, 2)
    assert _big_row(gateway) is None


def test_a_model_that_is_here_again_is_no_longer_said_to_be_missing(gateway, engine, monkeypatch):
    # Deleted elsewhere, loaded, and downloaded again as the row advised: "This model isn't
    # installed" stood over it in the menu for another half an hour, with either engine.
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.3)
    here = [{"name": "qwen3:8b", "size": 5 * GB}]
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: list(here))

    def gone(*_a, **_k):
        raise ModelMissingError("It isn't installed.")

    def missing():
        gateway.model_catalog()  # what the page asks for as the menu opens, and after a download
        return {m["name"] for m in gateway.memory_status()["models"] if m["state"] == "error"}

    monkeypatch.setattr(OllamaClient, "load", gone)
    monkeypatch.setattr(engine, "act", gone)
    engine.shown = []
    here.clear()
    gateway.load_model("qwen3:8b")
    until(lambda: missing() == {"qwen3:8b"})  # or the next load calls this one off
    gateway.load_model(BIG)
    until(lambda: missing() == {"qwen3:8b", BIG}, 30)  # a busy computer takes its time for both
    time.sleep(0.4)
    assert missing() == {"qwen3:8b", BIG}
    here.append({"name": "qwen3:8b", "size": 5 * GB})
    until(lambda: missing() == {BIG})
    engine.shown = [row()]
    until(lambda: missing() == set())


def test_a_list_from_before_says_nothing_about_a_model_that_is_gone(gateway, monkeypatch):
    # On a busy computer Ollama takes its time over the list. One asked for while the model was
    # there came in seconds after its load had failed, and took "isn't installed" away again.
    asked, answered = threading.Event(), threading.Event()

    def slowly(_self):
        asked.set()
        answered.wait(5)
        return [{"name": "qwen3:8b", "size": 5 * GB}]

    def gone(*_a, **_k):
        raise ModelMissingError("It isn't installed.")

    monkeypatch.setattr(OllamaClient, "list_models_detailed", slowly)
    monkeypatch.setattr(OllamaClient, "load", gone)
    look = threading.Thread(target=gateway.model_catalog, daemon=True)
    look.start()
    assert asked.wait(5)
    gateway.load_model("qwen3:8b")
    until(lambda: [m["state"] for m in gateway.memory_status()["models"]] == ["error"])
    answered.set()
    look.join(5)
    assert [m["state"] for m in gateway.memory_status()["models"]] == ["error"]
    time.sleep(0.05)  # Windows' clock stands still for 16 ms, and one from the same moment won't do
    gateway.model_catalog()  # this one was asked for since
    assert gateway.memory_status()["models"] == []


@pytest.mark.parametrize("code", ["no_service_running", "service_unavailable"])
def test_a_magnitude_that_goes_as_it_is_told_to_load_says_the_same(
    gateway, engine, monkeypatch, code
):
    # Killed while it loads, 0.3.51 answers the order itself with one of these: the first when all
    # of it is gone, the second while its engine starts again. The row said "Magnitude closed or
    # restarted." with no way on, or "a reason that Cagentic doesn't know".
    engine.shown = [row()]

    def dies(_action, _model, _wanted=None):
        raise magnitude._error("Magnitude service is unavailable", code)

    monkeypatch.setattr(engine, "act", dies)
    gateway.load_model(BIG)
    failed = until(lambda: _big_row(gateway)["state"] == "error" and _big_row(gateway))
    assert failed["error"].startswith("Magnitude closed while it was loading this model. Try again")
    assert failed["code"] == "crashed"


@pytest.fixture()
def ollamas(monkeypatch):
    """What Ollama has in memory, and gives up when it is asked to."""
    inside = {"qwen3:8b": 6 * GB, "gemma4:4b": 3 * GB}
    monkeypatch.setattr(
        OllamaClient,
        "loaded_models",
        lambda _self, **_k: [{"name": n, "size": size} for n, size in inside.items()],
    )
    monkeypatch.setattr(
        OllamaClient, "unload", lambda _self, name, **_k: inside.pop(name, 0) or True
    )
    return inside


def test_a_load_waits_until_the_other_engine_has_left_the_memory(
    gateway, engine, ollamas, monkeypatch
):
    # The load began the moment Ollama had been told, and Magnitude fitted a 35 GB model into
    # what was free at that moment: next to nothing of the graphics card.
    agreed = []
    monkeypatch.setattr(
        OllamaClient, "unload", lambda _self, name, **_k: bool(agreed.append(name) or True)
    )
    gateway.load_model(BIG)
    until(lambda: sorted(agreed) == ["gemma4:4b", "qwen3:8b"])
    time.sleep(0.3)
    assert engine.asked == []
    ollamas.clear()
    until(lambda: engine.asked == [("load", BIG_ID)])


def test_a_model_that_is_answering_keeps_its_memory_until_it_is_done(gateway, engine, ollamas):
    # "Load" on a model of the other engine during a reply loaded it into what the first one left
    # over, where it stayed slow. The other models go at once.
    gateway._begin_reply(lambda *a: None)
    gateway.load_model(BIG)
    until(lambda: list(ollamas) == ["qwen3:8b"])
    time.sleep(0.3)
    assert engine.asked == [] and list(ollamas) == ["qwen3:8b"]
    gateway._end_reply()
    until(lambda: engine.asked == [("load", BIG_ID)])
    assert not ollamas


def test_a_load_says_that_it_waits_for_a_reply_and_can_be_cancelled(gateway, engine, monkeypatch):
    engine.shown = [row(state="loaded")]
    assert "error" not in gateway.set_model(BIG)
    gateway._begin_reply(lambda *a: None)
    gateway.load_model("qwen3:8b")
    until(lambda: [m["waits_for"] for m in gateway.model_memory.rows()] == ["reply"])
    gateway.unload_model("qwen3:8b")
    gateway._end_reply()
    time.sleep(0.3)
    assert gateway.model_memory.rows() == []
    assert engine.asked == []  # and nobody freed the other one for it


def test_two_loads_that_are_both_waited_for_take_turns(gateway, engine, monkeypatch):
    # A message waited for Magnitude's model, and Load was pressed on one of Ollama's: both went
    # into memory side by side, 36 and 35 GB on a computer of 63 (reproduced Dec 2026).
    inside, brought = {}, []
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_k: list(inside.values()))
    monkeypatch.setattr(OllamaClient, "load", lambda _self, name, _call: brought.append(name))
    waited_for = [BIG]
    monkeypatch.setattr(gateway, "_at_work", lambda spec: spec in waited_for)
    engine.shown = [row(state="loading")]
    gateway.load_model(BIG)
    until(lambda: engine.asked == [("load", BIG_ID)])
    gateway.load_model("qwen3:8b")

    def waits():
        return [m["waits_for"] for m in gateway.model_memory.rows() if m["name"] == "qwen3:8b"]

    until(lambda: waits() == ["load"])
    engine.shown = [row(state="loaded")]  # it is in, and answers
    until(lambda: waits() == ["reply"])
    assert not brought and engine.asked == [("load", BIG_ID)]
    waited_for.clear()
    until(lambda: engine.asked[1:] == [("stop", BIG_ID)] and waits() == ["room"])
    engine.shown = []
    until(lambda: brought == ["qwen3:8b"])


def test_of_two_loads_that_are_waited_for_the_first_does_not_wait(gateway, engine, monkeypatch):
    # Each waiting for the other would never end.
    calls = []

    def load(_self, name, call):
        calls.append(name)
        call.wait(5)

    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_k: [])
    monkeypatch.setattr(OllamaClient, "load", load)
    monkeypatch.setattr(gateway, "_at_work", lambda _spec: True)
    engine.shown = [row("hf:a/b/last-Q4_K_M.gguf", state="unloading")]
    gateway.load_model("qwen3:8b")  # waits for the one that is leaving
    gateway.load_model(BIG)
    engine.shown = []
    until(lambda: calls == ["qwen3:8b"])
    time.sleep(0.3)
    assert engine.asked == []  # and this one waits for it
    until(lambda: [m["waits_for"] for m in gateway.big_memory.rows()] == ["load"])
    gateway.unload_model("qwen3:8b")
    until(lambda: engine.asked == [("load", BIG_ID)])


@pytest.fixture()
def coarse_clock(monkeypatch):
    """A clock that stands still between its steps, as Windows' does for 16 ms (Python 3.12)."""
    exact = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: exact() // 10 * 10.0)


def test_two_loads_asked_for_at_the_same_moment_do_not_wait_for_each_other(
    gateway, engine, monkeypatch, coarse_clock
):
    # With the time as their only order, each of them took the other for the first (Dec 2026).
    calls, done = [], threading.Event()
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_k: [])
    monkeypatch.setattr(OllamaClient, "load", lambda _self, name, _c: calls.append(name))
    monkeypatch.setattr(gateway, "_at_work", lambda _spec: True)
    engine.shown = [row("hf:a/b/last-Q4_K_M.gguf", state="unloading")]
    gateway.load_model("qwen3:8b")  # both wait for the one that is leaving
    gateway.load_model(BIG)
    engine.shown = []
    done.wait(1.0)
    assert (calls, engine.asked) == (["qwen3:8b"], [("load", BIG_ID)])


def test_two_big_loads_asked_for_at_the_same_moment_come_one_after_the_other(
    gateway, engine, monkeypatch, coarse_clock
):
    # Magnitude drops the first for the second, and both went ahead with the time as their order.
    other = "hf:a/b/other-Q4_K_M.gguf"
    monkeypatch.setattr(gateway, "_at_work", lambda _spec: True)
    engine.shown = [row(state="loading"), row(other, state="installed")]
    gateway.load_model(BIG)
    gateway.load_model("magnitude:" + other)
    threading.Event().wait(1.0)
    assert engine.asked == [("load", BIG_ID)]


def test_a_second_big_model_does_not_push_out_the_one_a_message_waits_for(
    gateway, engine, monkeypatch
):
    # Magnitude drops a load for the next one it hears of. The message then asked for its model
    # again, which dropped the other one, and of the press on Load nothing was left (Dec 2026).
    other = "hf:a/b/other-Q4_K_M.gguf"
    waited_for = [BIG]
    monkeypatch.setattr(gateway, "_at_work", lambda spec: spec in waited_for)
    engine.shown = [row(state="loading"), row(other, state="installed")]
    gateway.load_model(BIG)
    until(lambda: engine.asked == [("load", BIG_ID)])
    gateway.load_model("magnitude:" + other)

    def waits():
        rows = gateway.big_memory.rows()
        return next((m["waits_for"] for m in rows if m["name"].endswith(other)), None)

    until(lambda: waits() == "load")
    engine.shown[0] = row(state="loaded")
    until(lambda: waits() == "reply")
    assert engine.asked == [("load", BIG_ID)]
    waited_for.clear()
    until(lambda: engine.asked[1:] == [("load", other)])


def test_a_load_waits_until_one_that_was_called_off_has_left(gateway, engine, monkeypatch):
    # A load that is called off has no row any more, so the next one didn't wait for the 20 GB
    # that had arrived: Ollama fitted its model into what was free beside them.
    brought = []
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_k: [])
    monkeypatch.setattr(OllamaClient, "load", lambda _self, name, _call: brought.append(name))
    engine.shown = [row(state="loading")]
    gateway.load_model(BIG)
    until(lambda: engine.asked == [("load", BIG_ID)])
    gateway.load_model("qwen3:8b")
    until(lambda: engine.asked[1:] == [("stop", BIG_ID)])
    time.sleep(0.3)
    assert not brought
    engine.shown = [row()]
    until(lambda: brought == ["qwen3:8b"])


@pytest.mark.parametrize("somebody", ["the person", "another program"])
def test_a_big_model_that_was_pushed_out_was_not_cancelled(gateway, engine, monkeypatch, somebody):
    # Magnitude has one model in memory. Another program's took the place of the one a message was
    # waiting for, and the message ended with "Loading Qwen4 35B A3B was cancelled" (Dec 2026).
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.0)
    engine.shown = [row()]
    assert "error" not in gateway.set_model(BIG)
    ended = []

    def message():
        try:
            gateway._bring_in_model(gateway.engine, lambda *_told: None, hang_up.Call())
            ended.append("in memory")
        except Exception as exc:
            ended.append(str(exc))

    threading.Thread(target=message, daemon=True).start()
    until(lambda: engine.asked == [("load", BIG_ID)])
    engine.shown = [row(state="loading")]
    time.sleep(1.2)  # until the message has seen it
    if somebody == "the person":
        gateway.unload_model(BIG)
        engine.shown = [row()]
        until(lambda: ended)
        assert ended[0].endswith("was cancelled, so there is no answer.")
        return
    engine.shown = [row()]
    until(lambda: ended or engine.asked == [("load", BIG_ID)] * 2)
    engine.shown = [row(state="loaded")]
    until(lambda: ended)
    assert ended == ["in memory"]


def test_a_load_cancelled_as_a_message_begins_to_wait_for_it_stays_cancelled(
    gateway, engine, monkeypatch
):
    # Chosen, sent, cancelled within a second. The message was still taking its first look at what
    # is in memory, a process of Magnitude's: it found nothing there and had the model loaded again.
    engine.shown = [row()]
    assert "error" not in gateway.set_model(BIG)
    gateway.load_model(BIG)
    until(lambda: engine.asked == [("load", BIG_ID)])
    looks, cancelled, ended = threading.Event(), threading.Event(), []

    def look(_patience):
        if threading.current_thread().name == "message":
            looks.set()
            cancelled.wait(5)
        return Answer(1, engine.rows(), None)

    def message():
        try:
            gateway._bring_in_model(gateway.engine, lambda *_told: None, hang_up.Call())
        except Exception as exc:
            ended.append(str(exc))

    monkeypatch.setattr(engine, "look", look)
    threading.Thread(target=message, name="message", daemon=True).start()
    until(looks.is_set)
    gateway.unload_model(BIG)
    cancelled.set()
    until(lambda: ended)
    assert ended[0].endswith("was cancelled, so there is no answer.")
    assert engine.asked.count(("load", BIG_ID)) == 1


def test_a_load_says_it_makes_room_only_when_there_is_something_to_free(
    gateway, engine, monkeypatch
):
    # With Magnitude installed each load began with a second of "Making room in memory", the time
    # its list takes, also when it held nothing at all.
    looked = threading.Event()
    monkeypatch.setattr(OllamaClient, "load", lambda _self, _name, call: call.wait(5))
    monkeypatch.setattr(engine, "rows", lambda: looked.wait(5) and list(engine.shown))
    said = []

    def reason():
        op = gateway.model_memory._ops.get("qwen3:8b") or {}
        said.append(op.get("waits_for", ""))
        return said[-1]

    gateway.model_memory.load("qwen3:8b")
    time.sleep(0.2)
    assert reason() == ""
    engine.shown = [row(state="loaded")]
    looked.set()
    until(lambda: reason() == "room")
    engine.shown = []
    until(lambda: engine.asked == [("stop", BIG_ID)] and reason() == "")
    gateway.unload_model("qwen3:8b")


def test_a_download_repairs_a_magnitude_that_cannot_start(gateway, engine):
    # Its file was there, so nothing installed it any more, and it never started: each download
    # of a big model ended with "didn't start" (a half installed 0.3.51, Dec 2026).
    engine.broken, engine.alive = True, False
    result, status = gateway.start_pull(BIG)
    assert status == 200 and result["needs_setup"] is True
    assert engine.installed == 0
    gateway.start_pull(BIG, setup=True)
    until(lambda: engine.installed == 1)


def test_delete_is_the_same_button_too(gateway, engine):
    engine.shown = [row()]
    result, status = gateway.delete_local_model(BIG)
    assert status == 200 and [m["name"] for m in result["models"]] == ["qwen3:8b"]
    assert engine.asked == [("rm", BIG_ID)]
    assert gateway.delete_local_model("magnitude:--force")[1] == 400


def test_a_delete_says_why_magnitude_did_not_start(gateway, engine, monkeypatch):
    # "It didn't start. Try again." stood there while another program sat at its port.
    monkeypatch.setattr(engine, "ensure", lambda: False)
    engine.shown = [row()]
    engine.trouble = "Another program is using port 10100, which Magnitude needs to run this model."
    result, status = gateway.delete_local_model(BIG)
    assert status == 502
    assert result["error"] == "Nothing was deleted. " + engine.trouble


def test_after_a_delete_the_next_model_is_one_the_list_shows(gateway, engine):
    copy = row("local:qwen3-8b:5fcea1302ac6", name="qwen3:8b", found_in="Ollama", external=True)
    engine.shown = [row(), copy]
    assert "error" not in gateway.set_model(BIG)
    result, status = gateway.delete_local_model(BIG)
    assert status == 200 and result["model"] == "qwen3:8b"


def test_magnitudes_refusals_do_not_quote_its_command_line():
    told = "Q4 needs 184.4 GB more memory than this computer can provide. Download it anyway with: "
    error = magnitude._error(told + "magnitude models pull x --force")
    assert isinstance(error, magnitude.MagnitudeRefused)
    assert str(error) == (
        "This model needs 184.4 GB more memory than this computer has. Try a smaller one."
    )


# ------------------------------------------------------- Magnitude's own versions ----

OWN = "magnitudedev/Muse-Glimmer-1.5-30B-Magnitude"
OWN_EQ3 = f"magnitude:hf:{OWN}/EQ3/Muse-Glimmer-1.5-30B-EQ3.gguf"


def glimmer(gateway, monkeypatch, repo=OWN, labels=(("EQ2", 7), ("EQ3", 10.45), ("EQ4", 20))):
    """Not a mixture of experts, which is what went to Magnitude until now."""
    unreadable(monkeypatch, "EQ2", "EQ3", "EQ4")
    gateway._kinds = Latest(lambda: {"museglimmer": ""})
    name = "Muse-Glimmer-1.5-30B"
    about = {"pipeline_tag": "text-generation", "gguf": {"architecture": "museglimmer"}}
    about |= {"tags": ["gguf", "dflash"], "id": repo}
    on_the_hub(monkeypatch, about, *((f"{q}/{name}-{q}.gguf", size) for q, size in labels))
    return gateway.hub_files(repo)


def test_magnitudes_own_files_go_to_magnitude_and_say_why(gateway, roomy, monkeypatch):
    # They were offered with Ollama, which can't open them, and looked like anybody's upload.
    info = glimmer(gateway, monkeypatch)
    assert all(local_models.is_big(q["model"]) for q in info["quants"])
    assert info["recommended"] == OWN_EQ3 and not info.get("unsupported")
    files = {q["label"]: q for q in info["quants"]}
    assert files["EQ3"]["fit"] == "good" and files["EQ4"]["fit"] != "good"
    assert files["EQ3"]["hint"] == "3-bit"
    assert not any(q.get("unsupported") for q in info["quants"])
    assert [r["kind"] for r in info["why"]] == ["fits", "helper", "quality"]
    told = " ".join(r["text"] for r in info["why"])
    assert "92% of the time" in told and "managed 90%" in told
    model_hub.clear_cache()


def test_ollamas_context_length_does_not_make_magnitudes_file_slow(gateway, roomy, monkeypatch):
    # At 1024K "it needs about 69 GB". Magnitude never hears of that setting.
    monkeypatch.setattr(gateway, "_computer", lambda: (hardware.detect(), 1024 * 1024))
    files = {q["label"]: q for q in glimmer(gateway, monkeypatch)["quants"]}
    assert files["EQ3"]["fit"] == "good"
    model_hub.clear_cache()


def test_only_magnitudes_own_versions_are_praised(gateway, roomy, monkeypatch):
    info = glimmer(gateway, monkeypatch, "unsloth/Muse-Glimmer-1.5-30B-GGUF", (("Q4_K_M", 9),))
    assert info["why"] == [] and not local_models.is_big(info["quants"][0]["model"])
    model_hub.clear_cache()


def test_nothing_is_promised_where_none_of_its_files_fits(gateway, monkeypatch):
    small = hardware.Hardware(ram=4 * GB)
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: small)
    info = glimmer(gateway, monkeypatch)
    assert info["recommended"] == "" and info["why"] == []
    model_hub.clear_cache()


def test_an_older_magnitude_is_updated_only_after_a_yes(gateway, engine, monkeypatch):
    monkeypatch.setattr(magnitude, "outdated", lambda: True)
    result, status = gateway.start_pull(OWN_EQ3)
    assert status == 200 and result["needs_setup"] is result["update"] is True
    assert engine.installed == 0 and result["pulls"] == []
    engine.shown = [row(id=OWN_EQ3.removeprefix("magnitude:"))]
    gateway.start_pull(OWN_EQ3, setup=True)
    until(lambda: gateway.list_pulls()[0]["state"] == "done")
    assert engine.installed == 1 and engine.updated


def test_every_other_model_does_without_an_update(gateway, engine, monkeypatch):
    monkeypatch.setattr(magnitude, "outdated", lambda: True)
    engine.shown = [row()]
    assert "needs_setup" not in gateway.start_pull(BIG)[0]
    pull(gateway, "done")
    assert engine.installed == 0


def test_a_file_only_magnitude_opens_never_goes_to_ollama(gateway):
    assert gateway._pull_with_ollama(OWN_EQ3, "") is False


def test_a_model_that_magnitude_runs_partly_from_the_disk_is_not_too_big(
    gateway, engine, monkeypatch
):
    """NemoChonk Nano 95B had been answering, and the list said "Too big for this computer"."""
    monkeypatch.setattr(
        gateway, "_computer", lambda: (hardware.Hardware(ram=64 * GB, vram=16 * GB), 32768)
    )

    def label(**said):
        engine.shown = [row(size=105 * GB, **said)]
        listed = next(m for m in gateway.installed_models()["models"] if m["name"] == BIG)
        return listed["fit"], listed["unsupported"]

    assert label(fit="yes", streamed=True) == ("slow", "")
    assert label(fit="yes") == ("slow", "")
    assert label(fit="checking") == ("unknown", "")
    fit, why = label(fit="no")
    assert fit == "no" and "more memory" in why


def test_what_has_no_room_in_memory_is_slow_with_magnitude_not_too_big():
    """ "Too big" stood at models that Magnitude runs off the SSD (Mete, Jan 2027)."""
    owner = hardware.Hardware(ram=64 * GB, vram=16 * GB)

    def label(size, hw=owner, repo=REPO, kind="qwen4exp"):
        listing = {"repo": repo, "quants": [_quant(size, "a-Q4_K_M.gguf")], "recommended": ""}
        info = local_models.route_quants(listing, kind, hw, set(), set(), context=32768)
        assert info["recommended"] == "", "it can be had, and is nothing to recommend"
        [q] = info["quants"]
        return q["fit"], local_models.is_big(q["model"])

    assert label(105 * GB) == label(220 * GB) == ("slow", True)
    assert label(500 * GB) == ("no", True)
    # Magnitude 0.3.60 takes nothing there that the memory can't hold.
    assert label(105 * GB, hardware.Hardware(ram=64 * GB)) == ("no", True)
    # No mixture of experts: all of it works for every word, and Magnitude doesn't get it.
    assert label(105 * GB, repo="a/Llama-3.3-70B-GGUF", kind="llama") == ("no", False)


def test_a_search_result_says_when_magnitude_runs_it():
    owner = hardware.Hardware(ram=64 * GB, vram=16 * GB)

    def marked(repo, kind, size, fit, hw=owner):
        row = {"id": repo, "architecture": kind, "fit_size": size, "fit": fit, "fit_note": "x"}
        local_models.name_engine([row], hw, 32768)
        return row["fit"], row["big"]

    assert marked(REPO, "qwen4exp", 105 * GB, "no") == ("slow", True)
    assert marked(REPO, "qwen4exp", 5 * GB, "good") == ("good", False)  # fits the card: Ollama's
    assert marked("a/Llama-3.3-70B-GGUF", "llama", 105 * GB, "no") == ("no", False)
    assert marked("magnitudedev/Glimmer-30B-Magnitude", "glimmer", 9 * GB, "good") == ("good", True)
    elsewhere = hardware.Hardware(elsewhere=True)
    assert marked(REPO, "qwen4exp", 105 * GB, "unknown", elsewhere) == ("unknown", False)


def test_what_magnitude_said_of_a_model_is_remembered_while_it_is_off(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(magnitude, "executable", lambda: "magnitude")
    real = magnitude.Engine()
    real._remember([row(fit="yes", streamed=True), row("other", fit="no")])
    real._remember([row(fit="checking"), row("other", fit="checking")])
    monkeypatch.setattr(magnitude, "engine", real)
    monkeypatch.setattr(real, "look", lambda *_a: magnitude_look([]))
    big, other = local_models.installed(set())
    too_big = {"fit": "no", "fit_note": ""}
    assert local_models.fit_here(big, too_big)["fit"] == "slow"
    # Said in the list, but choosing it has Magnitude look again: there may be more memory by now.
    assert local_models.fit_here(other, too_big)["fit"] == "no" and other["unsupported"] == ""


def magnitude_look(rows):
    from types import SimpleNamespace

    return SimpleNamespace(value=rows)


def test_the_context_length_of_ollama_makes_no_magnitude_model_too_big(gateway, engine):
    """At 1024K, 52 GB for the conversation alone were added to models that Magnitude had loaded with
    128K, and that had been answering (Mete's PC, Dec 2026)."""
    gateway.config["ollama"] = {"num_ctx": 1024 * 1024}
    engine.shown = [row(size=30 * GB, context=0)]
    listed = {m["name"]: m for m in gateway.installed_models()["models"]}
    assert listed[BIG]["fit"] in ("good", "slow")
    # Ollama does load its own with it, and the note says what is in the way.
    assert listed["qwen3:8b"]["fit"] == "no"
    assert listed["qwen3:8b"]["fit_note"].startswith("With a context length of 1024K")
    assert local_models.big_picks(CARD, context=1024 * 1024), "nor any that it suggests"


def test_a_file_that_magnitude_will_run_is_measured_with_its_context():
    file = f"{BIG_ID.split('/', 3)[-1]}"
    listing = {"repo": REPO, "quants": [_quant(30 * GB, file)], "recommended": ""}
    routed = local_models.route_quants(
        listing, "qwen4exp", CARD, set(), set(), context=1024 * 1024, longest=0
    )
    [q] = routed["quants"]
    assert q["model"].startswith("magnitude:") and q["fit"] != "no"


def _quant(size, file):
    return {"model": f"hf.co/{REPO}:Q4_K_M", "files": [file], "size": size, "fit": "no"}


def test_a_context_length_is_not_changed_under_a_reply(gateway, engine, monkeypatch):
    model = "hf:a/b/c.gguf"
    spec = f"magnitude:{model}"
    assert gateway.set_model_context(spec, 65536)[1] == 200
    assert engine.asked[-1] == ("context", model, 65536)
    asked = len(engine.asked)
    for other, tokens in (("small:1b", 65536), (spec, "64K"), (spec, True), (spec, 0)):
        assert gateway.set_model_context(other, tokens)[1] == 400
    monkeypatch.setattr(gateway, "_at_work", lambda _spec: True)
    answer, status = gateway.set_model_context(spec, 32768)
    assert status == 409 and "reply" in answer["error"]
    assert len(engine.asked) == asked


# -- what Magnitude itself says of a file, before a download ---------------------------


def says(fit, streamed=False, **bytes_):
    parts = {key: int(bytes_.get(key, 0) * GB) for key in ("gpu", "ram", "disk", "short_by")}
    return {"fit": fit, "streamed": streamed, **parts}


def told(gateway, repo=REPO):
    return until(lambda: (got := gateway.hub_files(repo)) and not got["asking"] and got)


def test_magnitudes_own_answer_takes_the_place_of_the_estimate(gateway, engine, monkeypatch):
    files(monkeypatch)
    runs_all(gateway)
    with monkeypatch.context() as quiet:
        quiet.setattr(magnitude_verdicts.asking, "about", lambda *_a: False)
        _, middle, large = gateway.hub_files(REPO)["quants"]
    assert large["fit"] == "slow"  # as far as we can tell
    engine.verdicts = {
        local_models.bare(middle["model"]): says("yes", streamed=True, gpu=12, ram=10, disk=13),
        local_models.bare(large["model"]): says("no", short_by=7),
    }
    assert gateway.hub_files(REPO)["asking"]  # nobody waits for it: the page looks again
    _, middle, large = told(gateway)["quants"]
    assert local_models.is_big(middle["model"])
    assert middle["fit"] == "slow" and "on the disk" in middle["fit_note"]
    assert not local_models.is_big(large["model"]) and large["fit"] == "no"  # Ollama's again
    # It is kept, so the next look asks nobody.
    asked = len(engine.inspected)
    assert not gateway.hub_files(REPO)["asking"] and len(engine.inspected) == asked


@pytest.mark.parametrize(
    ("said", "reckoned", "expected"),
    [
        (says("yes", gpu=12), "slow", "good"),  # all on the card, whatever we thought
        (says("yes", gpu=12, ram=8), "good", "good"),
        (says("yes", gpu=12, ram=18), "no", "slow"),  # it fits, if only just
        (says("yes", streamed=True, gpu=12, ram=8, disk=1), "good", "good"),  # isn't felt
        (says("yes", streamed=True, gpu=12, ram=8, disk=20), "good", "slow"),
        (says("no", short_by=3), "good", "no"),
        (says("checking"), "slow", "slow"),  # no answer is no verdict
    ],
)
def test_what_magnitude_says_is_told_in_the_same_three_words(said, reckoned, expected):
    judged = {"fit": reckoned, "fit_note": "ours"}
    assert local_models.as_told(said, judged, 35 * GB, CARD)["fit"] == expected


def test_a_no_says_how_much_is_missing():
    note = local_models.as_told(says("no", short_by=3), {"fit": "slow"}, 35 * GB, CARD)["fit_note"]
    assert "3.2 GB more than it can have" in note


def test_an_answer_counts_for_this_computer_and_for_a_week(engine, monkeypatch):
    engine.verdicts = {BIG_ID: says("no")}
    asking = magnitude_verdicts.asking
    assert asking.now(REPO, CARD, 5) == engine.verdicts
    more = hardware.Hardware(ram=128 * GB, gpu="Card", vram=16 * GB)
    assert magnitude_verdicts.known(REPO, more) == {}
    later = time.time() + magnitude_verdicts.KEEP + 1
    monkeypatch.setattr(magnitude_verdicts.time, "time", lambda: later)
    assert magnitude_verdicts.known(REPO, CARD) == {}


def test_hugging_face_is_left_alone_after_it_refused(engine):
    # It counts per five minutes, and a page that is open asks every second or two. Downloads come
    # from there as well.
    engine.refuse = magnitude.MagnitudeError("429")
    asking = magnitude_verdicts.asking
    assert asking.now(REPO, CARD, 5) == {}
    assert asking.about(REPO, CARD) is False
    assert engine.inspected == [REPO]


def test_magnitude_is_not_started_for_it_while_a_model_is_in_memory(engine):
    engine.alive = False
    asking = magnitude_verdicts.asking
    assert asking.now(REPO, CARD, 5) == {} and not engine.started
    engine.verdicts = {BIG_ID: says("yes")}
    asking.about(REPO, CARD, lambda: True)
    until(lambda: magnitude_verdicts.known(REPO, CARD))
    assert engine.started == 1


def test_an_updated_magnitude_is_asked_again(engine):
    engine.verdicts = {BIG_ID: says("unsupported")}
    magnitude_verdicts.asking.now(REPO, CARD, 5)
    magnitude_verdicts.forget()
    assert magnitude_verdicts.known(REPO, CARD) == {}


# -- a model that is in Ollama, run by Magnitude ------------------------------------------

FOUND = "local:qwen4-35b-a3b:ab12"
TAG, TWIN = f"hf.co/{REPO}:UD-Q4_K_M", "mine:latest"


@pytest.fixture()
def both(gateway, engine, monkeypatch):
    """A mixture of experts that Ollama has under two names, and Magnitude has found."""
    here = [
        {"name": TAG, "digest": "a", "size": 35 * GB, "details": {"family": "qwen4exp"}},
        {"name": TWIN, "digest": "a", "size": 35 * GB, "details": {"family": "qwen4exp"}},
        {"name": "qwen3:8b", "digest": "b", "size": 5 * GB, "details": {"family": "qwen3"}},
    ]
    for m in here:
        m["modified_at"] = "2027-01-01T10:00:00Z"
    deleted = []

    def delete(_self, name):
        deleted.append(name)
        here[:] = [m for m in here if m["name"] != name]

    def detailed(client):
        now = {ollama_client.model_key(m["name"]): (m["name"], m["digest"]) for m in here}
        monkeypatch.setitem(ollama_client._LISTED, client.host, now)
        return [dict(m) for m in here]

    monkeypatch.setattr(OllamaClient, "list_models_detailed", detailed)
    monkeypatch.setattr(OllamaClient, "list_models", lambda _self: [m["name"] for m in here])
    monkeypatch.setattr(OllamaClient, "delete_model", delete)
    engine.shown = [
        row(FOUND, name=TAG, external=True, found_in="Ollama", vision=True, architecture="qwen4exp")
    ]
    gateway.installed_models()  # which names are one file is known from the list
    gateway.deleted = deleted
    return gateway


def listed(gateway):
    return {m["name"]: m for m in gateway.installed_models()["models"]}


def test_a_model_of_ollamas_moves_to_magnitude_without_a_download(both, engine):
    before = listed(both)
    assert set(before) == {TAG, TWIN, "qwen3:8b"}
    # A mixture of experts larger than the graphics card is what Magnitude is for.
    assert before[TAG]["takes"] == "better" and before["qwen3:8b"]["takes"] == ""
    result, status = both.run_with(TWIN, "magnitude")
    spec = f"magnitude:{FOUND}"
    assert (status, result["model"]) == (200, spec)
    assert not [asked for asked in engine.asked if asked[0] == "pull"]
    after = listed(both)
    assert set(after) == {spec, "qwen3:8b"}  # one file, one row
    assert set(after[spec]["shared"]) == {TAG, TWIN}
    assert after[spec]["sees"] and after[spec]["modified"]
    # The menu and the terminal have it once as well.
    (group,) = both.model_catalog()["groups"]
    assert [m["spec"] for m in group["models"]].count(spec) == 1 and len(group["models"]) == 2
    models, _ = model_choice.local(both.config)
    assert sorted(m.spec for m in models) == sorted([spec, "qwen3:8b"])


def test_what_was_chosen_by_the_old_name_goes_on(both):
    both.run_with(TAG, "magnitude")
    spec = f"magnitude:{FOUND}"
    for old in (TAG, TWIN, "mine", f"ollama:{TAG}"):
        assert local_models.as_run(old) == spec
    assert local_models.as_run("openai:gpt-5") == "openai:gpt-5"
    assert local_models.as_run("qwen3:8b") == "qwen3:8b"
    # And back: a chat that named Magnitude's goes on in Ollama.
    result, status = both.run_with(spec, "ollama")
    assert status == 200 and result["model"] in (TAG, TWIN)
    assert set(listed(both)) == {TAG, TWIN, "qwen3:8b"}
    assert local_models.as_run(spec) == result["model"] and local_models.as_run(TAG) == TAG


def test_the_chosen_model_moves_along(both):
    both.set_model(TWIN)
    both.run_with(TWIN, "magnitude")
    assert both._model_spec == both.default_model == f"magnitude:{FOUND}"


def test_what_magnitude_cannot_run_stays_with_ollama(both, engine):
    for found in ([], [row(FOUND, name=TAG, external=True, found_in="Ollama", fit="unsupported")]):
        engine.shown = found
        result, status = both.run_with(TAG, "magnitude")
        assert status == 502 and "stays with Ollama" in result["error"]
        assert set(listed(both)) == {TAG, TWIN, "qwen3:8b"}


def test_a_moved_model_is_deleted_in_ollama_under_all_its_names(both, engine):
    # `magnitude models rm` only hides a file that isn't its own: 35 GB stayed on the disk.
    both.run_with(TAG, "magnitude")
    _, status = both.delete_local_model(f"magnitude:{FOUND}")
    assert status == 200 and set(both.deleted) == {TAG, TWIN}
    assert ("stop", FOUND) in engine.asked and ("rm", FOUND) not in engine.asked
    # Magnitude still lists it for a moment, and nobody else does.
    assert engine.shown and set(listed(both)) == {"qwen3:8b"}
    assert local_models.as_run(TAG) == TAG


def test_moving_is_offered_only_where_it_can_work(both, engine, monkeypatch):
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    assert listed(both)[TAG]["takes"] == ""  # no second program for what runs already
    assert both.run_with("openai:gpt-5", "magnitude")[1] == 400
    assert both.run_with(TAG, "ollama")[1] == 400


def test_a_model_moves_also_when_magnitude_names_its_copy_without_pictures(
    both, engine, monkeypatch
):
    copy = f"{picture_part.NAME}:a"
    monkeypatch.setattr(picture_part, "_MODELS", {"here": {"a": {"name": TAG}}})
    monkeypatch.setattr(picture_part, "name_in_memory", lambda _c, _m: copy)
    seen = []

    def drop(_client, _model):
        seen.append({*local_models._run_by_magnitude()})
        engine.shown[0].update(name=TAG, vision=True)

    monkeypatch.setattr(picture_part, "drop", drop)
    engine.shown[0].update(name=copy, vision=False)
    before = listed(both)
    assert set(before) == {TAG, TWIN, "qwen3:8b"}  # the copy is nobody's model
    assert before[TAG]["takes"]
    result, status = both.run_with(TAG, "magnitude")
    assert status == 200
    spec = f"magnitude:{FOUND}"
    after = listed(both)[spec]
    assert after["sees"] and set(after["shared"]) == {TAG, TWIN}
    # No new copy was made meanwhile, nor is one later. Back in Ollama, it can be.
    ours = {model_key(TAG), model_key(TWIN)}
    assert seen == [ours] and local_models._run_by_magnitude() == ours
    both.run_with(spec, "ollama")
    assert local_models._run_by_magnitude() == set()
