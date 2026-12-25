"""Recommending models for this computer, and one row per model in the Hugging Face search.

Two things made choosing a model guesswork. Nothing said which of them this machine could run, so
the advice was a paragraph about "free memory"; and a Hugging Face search for a popular model
returned the same weights a dozen times, once per person who had re-uploaded them. The rules
pinned here: what was detected is never invented (an unreadable machine gets "unknown", not a
guess), a graphics card decides "runs well" while system memory decides "runs, slowly", and a
re-upload is folded under one row without becoming unreachable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cagentic import gateway as gateway_module
from cagentic import hardware, model_hub
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.hardware import Hardware
from cagentic.ollama_client import OllamaClient

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")

GB = 1024**3

GAMING_PC = Hardware(ram=32 * GB, gpu="NVIDIA GeForce RTX 4070", vram=12 * GB)
OFFICE_LAPTOP = Hardware(ram=8 * GB, gpu="Intel(R) UHD Graphics", vram=0)
MACBOOK = Hardware(ram=16 * GB, gpu="Apple M3", vram=0, unified=True)
UNKNOWN = Hardware()


# -- reading the machine ------------------------------------------------------------------------


def test_linux_memory_is_read_from_meminfo() -> None:
    text = "MemTotal:       32780128 kB\nMemFree:         1024 kB\n"
    assert hardware.parse_meminfo(text) == 32780128 * 1024
    assert hardware.parse_meminfo("nonsense") == 0


def test_the_largest_nvidia_card_is_the_one_reported() -> None:
    text = "NVIDIA GeForce GTX 1650, 4096\nNVIDIA GeForce RTX 4090, 24564\n"
    assert hardware.parse_nvidia_smi(text) == ("NVIDIA GeForce RTX 4090", 24564 * 1024**2)
    assert hardware.parse_nvidia_smi("command not found") == ("", 0)
    assert hardware.parse_nvidia_smi("") == ("", 0)


def test_a_windows_adapter_is_chosen_by_dedicated_memory() -> None:
    adapters = [
        ("Intel(R) UHD Graphics 770", 1 * GB),
        ("AMD Radeon RX 7800 XT", 16 * GB),
        ("Microsoft Basic Display Adapter", 0),
    ]
    assert hardware.pick_adapter(adapters) == ("AMD Radeon RX 7800 XT", 16 * GB)
    # Integrated graphics borrow system memory: the name is worth showing, the number is not
    # memory a model can have to itself.
    assert hardware.pick_adapter([("Intel(R) UHD Graphics 770", 1 * GB)]) == (
        "Intel(R) UHD Graphics 770",
        0,
    )
    assert hardware.pick_adapter([]) == ("", 0)


def test_detection_never_raises(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise OSError("no such thing")

    monkeypatch.setattr(hardware, "_read_ram", boom)
    monkeypatch.setattr(hardware, "_read_gpu", boom)
    hw = hardware.detect(refresh=True)
    assert hw.ram == 0 and hw.vram == 0
    hardware.detect(refresh=True)  # leave the cache honest for other tests


# -- will it run --------------------------------------------------------------------------------


def test_a_graphics_card_decides_what_runs_well() -> None:
    assert hardware.fit(GAMING_PC, int(5.2 * GB)) == "good"  # an 8B model on 12 GB
    assert hardware.fit(GAMING_PC, 14 * GB) == "slow"  # spills into the 32 GB of system memory
    assert hardware.fit(GAMING_PC, 40 * GB) == "no"


def test_without_a_graphics_card_only_small_models_run_well() -> None:
    assert hardware.fit(OFFICE_LAPTOP, 1 * GB) == "good"
    assert hardware.fit(OFFICE_LAPTOP, int(2.5 * GB)) == "slow"
    assert hardware.fit(OFFICE_LAPTOP, int(5.2 * GB)) == "no"


def test_apple_silicon_shares_its_memory_with_the_model() -> None:
    assert hardware.fit(MACBOOK, int(5.2 * GB)) == "good"
    assert hardware.fit(MACBOOK, 20 * GB) == "no"


def test_an_unreadable_machine_is_not_guessed_at() -> None:
    assert hardware.fit(UNKNOWN, 5 * GB) == "unknown"
    assert hardware.fit(GAMING_PC, 0) == "unknown"
    assert hardware.describe(UNKNOWN)["known"] is False


def test_the_summary_says_what_was_found() -> None:
    described = hardware.describe(GAMING_PC)
    assert described["known"] is True
    assert described["facts"] == [
        "32 GB memory",
        "NVIDIA GeForce RTX 4070",
        "12 GB graphics memory",
    ]
    assert hardware.describe(OFFICE_LAPTOP)["facts"] == ["8 GB memory", "Intel(R) UHD Graphics"]
    # 15.7 GB of usable memory is a "16 GB" machine to the person who bought it.
    assert hardware.describe(Hardware(ram=int(15.7 * GB)))["facts"] == ["16 GB memory"]


# -- what to recommend --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "billions"),
    [("8b", 8.0), ("270m", 0.27), ("1.7b", 1.7), ("e4b", 4.0), ("", 0.0), ("latest", 0.0)],
)
def test_a_size_tag_is_read_as_a_parameter_count(tag: str, billions: float) -> None:
    assert model_hub.tag_params(tag) == pytest.approx(billions * 1e9)


def test_picks_are_models_this_machine_runs_well() -> None:
    picks = model_hub.recommend(GAMING_PC)
    assert picks and picks[0]["role"] == "best"
    assert all(p["fit"] == "good" for p in picks)
    assert all(hardware.fit(GAMING_PC, p["size"]) == "good" for p in picks)
    assert len({p["model"] for p in picks}) == len(picks)
    # Nothing that can't hold a conversation.
    assert not any("embed" in p["model"] for p in picks)


def test_a_bigger_machine_is_offered_a_bigger_model() -> None:
    small = model_hub.recommend(OFFICE_LAPTOP)[0]
    large = model_hub.recommend(GAMING_PC)[0]
    assert large["size"] > small["size"]


def test_the_picks_cover_a_lighter_option_and_code() -> None:
    roles = [p["role"] for p in model_hub.recommend(GAMING_PC)]
    assert "fast" in roles and "code" in roles
    best, fast = (
        next(p for p in model_hub.recommend(GAMING_PC) if p["role"] == r) for r in ("best", "fast")
    )
    assert fast["size"] < best["size"]


def test_an_unreadable_machine_still_gets_a_safe_start() -> None:
    picks = model_hub.recommend(UNKNOWN)
    assert picks and all(p["fit"] == "unknown" for p in picks)
    # With nothing known, nothing above what an 8 GB laptop could load is suggested.
    assert all(p["size"] <= 3 * GB for p in picks)


def test_every_pick_is_a_tag_from_the_curated_library() -> None:
    known = {
        f"{entry['name']}:{size}" for entry in model_hub.OLLAMA_LIBRARY for size in entry["sizes"]
    }
    for hw in (GAMING_PC, OFFICE_LAPTOP, MACBOOK, UNKNOWN):
        assert {p["model"] for p in model_hub.recommend(hw)} <= known


def test_the_quant_recommended_is_the_best_one_that_fits() -> None:
    quants = [
        {"quant": "Q2_K", "size": 2 * GB, "model": "hf.co/a/b:Q2_K"},
        {"quant": "Q4_K_M", "size": int(4.7 * GB), "model": "hf.co/a/b:Q4_K_M"},
        {"quant": "Q8_0", "size": 8 * GB, "model": "hf.co/a/b:Q8_0"},
    ]
    info = {"repo": "a/b", "quants": quants, "recommended": "hf.co/a/b:Q4_K_M"}
    on_gaming = model_hub.fit_quants(info, GAMING_PC)
    assert on_gaming["recommended"] == "hf.co/a/b:Q4_K_M"
    assert [q["fit"] for q in on_gaming["quants"]] == ["good", "good", "good"]
    on_laptop = model_hub.fit_quants(info, OFFICE_LAPTOP)
    # Q4_K_M would not load in 8 GB without a graphics card, so the default moves down.
    assert on_laptop["recommended"] == "hf.co/a/b:Q2_K"
    assert [q["fit"] for q in on_laptop["quants"]] == ["good", "no", "no"]
    # The cached listing is shared between requests and must not be written to.
    assert "fit" not in quants[0] and info["recommended"] == "hf.co/a/b:Q4_K_M"


def test_a_quant_that_cannot_be_downloaded_is_never_the_recommendation() -> None:
    # Dec 2026, a 32 GB Mac: the pick for a 35B repo was a two-file quant that nothing could
    # download then, so it failed the moment it was clicked. Whole sets of parts work now
    # (split_models); files that only share a label still can't be fetched.
    MAC_32 = Hardware(ram=32 * GB, gpu="Apple M3 Pro", vram=0, unified=True)
    quants = [
        {"quant": "Q3_K_M", "size": 16 * GB, "model": "hf.co/a/b:Q3_K_M", "downloadable": True},
        {"quant": "Q4_K_M", "size": 17 * GB, "model": "hf.co/a/b:Q4_K_M", "downloadable": False},
    ]
    info = {"repo": "a/b", "quants": quants, "recommended": "hf.co/a/b:Q4_K_M"}
    assert model_hub.fit_quants(info, MAC_32)["recommended"] == "hf.co/a/b:Q3_K_M"
    quants[1]["downloadable"] = True
    assert model_hub.fit_quants(info, MAC_32)["recommended"] == "hf.co/a/b:Q4_K_M"
    quants[1]["downloadable"] = False
    only_that = {"repo": "a/b", "quants": quants[1:], "recommended": "hf.co/a/b:Q4_K_M"}
    assert model_hub.fit_quants(only_that, MAC_32)["recommended"] == ""


def test_a_quant_that_cannot_be_downloaded_offers_no_button() -> None:
    assert "cant:q.downloadable===false&&" in _JS
    row = _JS[_JS.index("function mbRenderChoices(") : _JS.index("function mbIsWanted(")]
    assert "(r.cant?'<span class=" in row and ":mbActionButton(" in row


# -- one row per model --------------------------------------------------------------------------


def _repo(repo_id: str, downloads: int = 0, base: str = "", **extra) -> dict:
    author, _, name = repo_id.partition("/")
    return {
        "id": repo_id,
        "author": author,
        "name": name,
        "downloads": downloads,
        "base": base,
        **extra,
    }


def test_reuploads_of_one_model_become_one_row() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("bartowski/Qwen2.5-7B-Instruct-GGUF", 900, "Qwen/Qwen2.5-7B-Instruct"),
            _repo("Qwen/Qwen2.5-7B-Instruct-GGUF", 500, "Qwen/Qwen2.5-7B-Instruct"),
            _repo("mradermacher/Qwen2.5-7B-Instruct-i1-GGUF", 50, "Qwen/Qwen2.5-7B-Instruct"),
            _repo("lmstudio-community/gemma-3-4b-it-GGUF", 70, "google/gemma-3-4b-it"),
        ]
    )
    assert [g["id"] for g in grouped] == [
        "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "lmstudio-community/gemma-3-4b-it-GGUF",
    ]
    # The model's own maker leads even when a re-upload has more downloads; the rest stay
    # reachable, most used first.
    assert [v["id"] for v in grouped[0]["variants"]] == [
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "mradermacher/Qwen2.5-7B-Instruct-i1-GGUF",
    ]
    assert grouped[1]["variants"] == []


def test_without_a_declared_base_the_name_groups_them() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("TheBloke/Mistral-7B-Instruct-v0.2-GGUF", 800),
            _repo("someone/mistral-7b-instruct-v0.2.Q4_K_M-GGUF", 5),
            _repo("QuantFactory/Mistral-7B-Instruct-v0.2-GGUF", 60),
        ]
    )
    assert len(grouped) == 1 and grouped[0]["id"] == "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
    assert len(grouped[0]["variants"]) == 2


def test_different_models_are_never_folded_together() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("a/Qwen2.5-7B-Instruct-GGUF", 9),
            _repo("a/Qwen2.5-14B-Instruct-GGUF", 8),
            _repo("a/Qwen2.5-Coder-7B-Instruct-GGUF", 7),
            # A fine-tune names the model it started from, but it is a different model.
            _repo(
                "b/Qwen2.5-7B-Instruct-abliterated-GGUF",
                6,
                "huihui/Qwen2.5-7B-Instruct-abliterated",
            ),
        ]
    )
    assert len(grouped) == 4 and all(g["variants"] == [] for g in grouped)


def test_the_order_of_the_search_is_kept() -> None:
    grouped = model_hub.group_repos(
        [_repo("x/Zeta-GGUF", 1), _repo("x/Alpha-GGUF", 99), _repo("y/Zeta-GGUF", 2)]
    )
    assert [g["name"] for g in grouped] == ["Zeta-GGUF", "Alpha-GGUF"]


def test_the_base_model_is_read_from_the_hub_tags() -> None:
    summary = model_hub._repo_summary(
        {
            "id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "tags": [
                "gguf",
                "base_model:Qwen/Qwen2.5-7B-Instruct",
                "base_model:quantized:Qwen/Qwen2.5-7B-Instruct",
            ],
        }
    )
    assert summary is not None and summary["base"] == "Qwen/Qwen2.5-7B-Instruct"
    finetune = model_hub._repo_summary(
        {"id": "a/b-GGUF", "tags": ["base_model:finetune:Qwen/Qwen2.5-7B-Instruct"]}
    )
    # Only "this is a quantization of X" makes two repositories the same model.
    assert finetune is not None and finetune["base"] == ""


# -- the gateway and the page -------------------------------------------------------------------


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: {"ollama": []})
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: GAMING_PC)
    (tmp_path / "root").mkdir(exist_ok=True)
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    return Gateway(agent, {"gateway": {"port": 19516}}, port=19516)


def test_the_gateway_reports_the_machine_and_its_picks(gw) -> None:
    result = gw.model_recommendations()
    assert result["hardware"]["facts"][0] == "32 GB memory"
    assert result["picks"][0]["role"] == "best"
    assert "error" not in result


def test_search_results_arrive_grouped(gw, monkeypatch) -> None:
    monkeypatch.setattr(
        model_hub,
        "search_hf",
        lambda query, sort, limit=30: [
            _repo("a/Phi-4-GGUF", 9, "microsoft/phi-4"),
            _repo("b/phi-4-GGUF", 3, "microsoft/phi-4"),
        ],
    )
    results = gw.hub_search("phi", "trending")["results"]
    assert len(results) == 1 and [v["id"] for v in results[0]["variants"]] == ["b/phi-4-GGUF"]


def test_library_sizes_say_whether_they_fit(gw) -> None:
    family = next(r for r in gw.library_search("llama3.1")["results"] if r["name"] == "llama3.1")
    assert family["fits"] == {"8b": "good", "70b": "no", "405b": "no"}
    assert family["best"] == "8b"


def test_the_browser_opens_on_recommendations() -> None:
    assert 'id="mbTabRec"' in _HTML and 'data-tab="recommended"' in _HTML
    assert "tab:'recommended'" in _JS
    assert "/api/models/recommended" in _JS
    assert "function mbRenderRecommended()" in _JS


def test_other_versions_stay_reachable_from_the_model() -> None:
    assert "function mbVariantsHtml(" in _JS
    assert "The same model from others" in _JS
    assert ".mb-variant" in _CSS


def test_fit_is_shown_as_a_status_not_a_colour_theme() -> None:
    assert "function mbFit(" in _JS
    for label in ("Runs well", "Runs slowly", "Too big"):
        assert label in _JS
    for rule in (".mb-fit-good", ".mb-fit-slow", ".mb-fit-no"):
        assert rule in _CSS
