"""Models of both local engines are one list with one set of buttons (Mete, Dec 2026).

Magnitude had its own tab, list, download bar and menu group beside Ollama's. These hold the two
together: one route per action, one row per model, and the engine picked for the person.
"""

from __future__ import annotations

import threading
import time

import pytest

from cagentic import gateway as gateway_module
from cagentic import hardware, local_models, magnitude, model_hub, ollama_support, providers
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient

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
        self.installed = self.gave_up = 0

    def rows(self):
        return [dict(m) for m in self.shown]

    def known_models(self):
        return []

    def picks(self):
        return self.suggested

    def ensure(self):
        return True

    def install(self):
        self.installed += 1

    def follow(self, model):
        return next((m for m in self.rows() if m["id"] == model), None)

    def give_up(self, _model):
        self.gave_up += 1

    def act(self, action, model):
        self.asked.append((action, model))
        if action == "pull" and self.refuse:
            raise self.refuse

    def delete(self, model):
        self.asked.append(("rm", model))
        self.shown = [m for m in self.shown if m["id"] != model]

    def limit_context(self, _model):
        pass

    def stop(self):
        pass


@pytest.fixture()
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    fake = Engine()
    monkeypatch.setattr(magnitude, "engine", fake)
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    monkeypatch.setattr(local_models.Downloads, "LOOK_EVERY", 0.01)
    monkeypatch.setattr(local_models.Downloads, "RETRY_DELAYS", (0.01, 0.01))
    return fake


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
    return Gateway(agent, {}, port=0)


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
    monkeypatch.setattr(gateway, "_unsupported", lambda _a: "")
    small, middle, large = gateway.hub_files(REPO)["quants"]
    # One rule for both engines: these used to be "Runs well", "Should run" and "Might run", and
    # the last was for 60 GB on a computer with 48.
    assert (small["model"], small["fit"]) == (f"hf.co/{REPO}:UD-Q2_K", "good")
    assert small["fit_note"] == "Fits your graphics card"
    assert (middle["model"], middle["fit"]) == (BIG, "good")
    assert "a small part of it works at a time" in middle["fit_note"]
    assert large["model"].startswith("magnitude:") and large["fit"] == "no"
    assert "32 GB of memory and 16 GB on the graphics card" in large["fit_note"]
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
    monkeypatch.setattr(gateway, "_unsupported", lambda _a: "")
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
        return {**about, "siblings": [{"rfilename": p} for p, _ in files]}

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", get)


def test_a_repository_that_cannot_chat_says_so_when_it_is_opened(gateway, monkeypatch):
    # Found by its full name. Its files used to have a green "Runs well" and a "Recommended".
    monkeypatch.setattr(gateway, "_unsupported", lambda _a: "")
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


def test_no_longer_a_conversation_is_counted_than_the_model_can_take(gateway, monkeypatch):
    # Phi 4 takes 16K at most, and Ollama gives it no more. With 32K counted, a file of 10 GB said
    # "it needs about 16 GB, more than your graphics card has room for".
    monkeypatch.setattr(gateway, "_unsupported", lambda _a: "")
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
    monkeypatch.setattr(gateway, "_unsupported", lambda _a: "")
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
    monkeypatch.setattr(gateway, "_unsupported", lambda _a: "")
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
    # Its own suggestions win once it has some, without the ones that fit the card anyway.
    engine.suggested = [
        {"id": "hf:a/b/small.gguf", "name": "Small", "size": 2 * GB, "desc": "", "speed": 90.0},
        {"id": "hf:a/b/large.gguf", "name": "Large", "size": 36 * GB, "desc": "", "speed": 12.0},
        {"id": "hf:a/b/slow.gguf", "name": "Slow", "size": 60 * GB, "desc": "", "speed": 4.0},
        {"id": "hf:a/b/huge.gguf", "name": "Huge", "size": 240 * GB, "desc": "", "speed": 2.0},
    ]
    big = [p for p in gateway.model_recommendations()["picks"] if p["role"] == "big"]
    assert [(p["title"], p["speed"]) for p in big] == [("Large", 12.0)]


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
    (group,) = gateway.model_catalog()["groups"]
    assert group["id"] == "local" and [m["spec"] for m in group["models"]] == list(rows)
    named = group["models"][0]
    # The same words a Hugging Face model in Ollama gets.
    assert (named["name"], named["owner"], named["source"]) == (
        "Qwen4-35B-A3B",
        "unsloth",
        "huggingface",
    )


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
    engine.shown = [row(state="downloading", completed=3, total=9)]
    entry, status = gateway.start_pull(BIG, "Qwen4")
    assert status == 200 and entry["pull"]["label"] == "Qwen4"
    until(lambda: pull(gateway, "running")["completed"] == 3)
    assert gateway.is_busy()  # a restart would cut it off
    engine.shown = [row()]
    assert pull(gateway, "done")["status"] == "Ready to use"
    assert not gateway.is_busy() and engine.asked == [("pull", BIG_ID)]
    assert gateway.dismiss_pull(BIG) == {"pulls": []}


def test_nothing_is_installed_before_a_yes(gateway, engine, monkeypatch):
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    result, status = gateway.start_pull(BIG)
    assert status == 200 and result["needs_setup"] and result["pulls"] == []
    assert engine.installed == 0 and engine.asked == []
    engine.shown = [row()]
    gateway.start_pull(BIG, setup=True)
    pull(gateway, "done")
    assert engine.installed == 1


def test_a_cancelled_download_is_cancelled_in_magnitude_too(gateway, engine):
    engine.shown = [row(state="downloading")]
    gateway.start_pull(BIG)
    until(lambda: engine.asked)
    assert gateway.cancel_pull(BIG)["pulls"][0]["state"] == "cancelled"
    until(lambda: ("cancel", BIG_ID) in engine.asked)


def test_a_cancel_during_the_setup_downloads_nothing(gateway, engine, monkeypatch):
    held, inside = threading.Event(), threading.Event()
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    monkeypatch.setattr(engine, "install", lambda: (inside.set(), held.wait(5)))
    gateway.start_pull(BIG, setup=True)
    assert inside.wait(5)
    gateway.cancel_pull(BIG)
    held.set()
    until(lambda: not [t for t in threading.enumerate() if t.name == "cagentic-pull"])
    assert engine.asked == [] and engine.gave_up == 0


def test_a_dropped_connection_is_tried_again_and_then_given_up(gateway, engine):
    engine.shown = [row(state="failed", error="No connection.", passing=True)]
    gateway.start_pull(BIG)
    failed = pull(gateway, "error")
    assert failed["error"] == "No connection. What had arrived was removed."
    assert engine.asked == [("pull", BIG_ID)] * 3 and engine.gave_up == 1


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


def test_load_and_unload_are_the_same_buttons(gateway, engine, monkeypatch):
    freed = []
    monkeypatch.setattr(gateway.model_memory, "unload_all", lambda: freed.append("ollama"))
    engine.shown = [row()]
    status, code = gateway.load_model(BIG)
    assert code == 200 and status["big"]
    assert [(m["name"], m["state"]) for m in status["models"]] == [(BIG, "loading")]
    until(lambda: ("load", BIG_ID) in engine.asked)
    assert freed == ["ollama"]  # room for it, as Ollama makes among its own
    engine.shown = [row(state="loaded", memory=20 * GB)]
    (loaded,) = gateway.memory_status()["models"]
    assert (loaded["size"], loaded["cpu_percent"]) == (20 * GB, 25)
    assert gateway.unload_model("", everything=True)[1] == 200
    assert engine.asked[-1] == ("stop", BIG_ID)


def test_a_load_that_fails_says_why_on_its_row(gateway, engine, monkeypatch):
    monkeypatch.setattr(local_models.Memory, "SETTLE", 0.0)
    engine.shown = [row(error="Not enough memory.")]
    gateway.load_model(BIG)
    failed = until(
        lambda: next((m for m in gateway.memory_status()["models"] if m["state"] == "error"), None)
    )
    assert failed["error"] == "Not enough memory."


def test_a_model_is_not_freed_while_something_is_being_answered(gateway, monkeypatch):
    monkeypatch.setattr(gateway.model_memory, "unload_all", lambda: pytest.fail("freed"))
    with gateway._turn_lock:
        gateway._make_room("magnitude")


def test_delete_is_the_same_button_too(gateway, engine):
    engine.shown = [row()]
    result, status = gateway.delete_local_model(BIG)
    assert status == 200 and [m["name"] for m in result["models"]] == ["qwen3:8b"]
    assert engine.asked == [("rm", BIG_ID)]
    assert gateway.delete_local_model("magnitude:--force")[1] == 400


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
