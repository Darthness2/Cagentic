"""The in-app model browser: Hugging Face search, quant listing, and Ollama pulls.

No network: the Hub is replaced at `model_hub._hf_get`, Ollama at the client
the PullManager is handed, and `requests` where the Ollama client itself is
under test.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
import requests

from cagentic import hardware, model_hub, pull_progress, pull_repair
from cagentic.hardware import Hardware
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
        ("Muse-Glimmer-1.5-30B-NVFP4.gguf", "NVFP4"),
        ("Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf", "PTQ1_0"),
        # What follows is the quantization of a part of it, not of the model.
        ("Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf", "PQ2_0"),
        ("maple-preview-TQ1_0-head-F16.gguf", "TQ1_0"),
        ("DeepSeek-V4.1-Flash-GSQ-RCO-IQ2_XS-Engram-Q2_K-00001-of-00007.gguf", "IQ2_XS"),
        # Made from a file with 16 bits.
        ("GLM-5.4-BF16.f16.gguf.Q6_K.gguf", "Q6_K"),
    ],
)
def test_quant_label_is_read_from_the_filename(filename, quant):
    assert model_hub.quant_of(filename) == quant


# ----------------------------------------------------------- Hugging Face --


MB, GB = 10**6, 10**9


def _tree(*entries, unit=1):
    return [{"type": "file", "path": p, "size": int(s * unit)} for p, s in entries]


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
    # The vision projector is not offered as a model to download, but it comes along with each:
    # Muse Glimmer 1.5 was listed with 15.7 GB and downloaded 19.5.
    assert info["vision"] is True
    assert all("mmproj" not in f for q in info["quants"] for f in q["files"])
    assert f16["split"] is True and f16["size"] == 16_000 + 900
    assert info["quants"][0]["size"] == 2_000 + 900


@pytest.mark.parametrize(
    "headers, wait",
    [
        ({"RateLimit": '"api";r=0;t=174'}, "3 minutes"),  # as Hugging Face sends it, Dec 2026
        ({"RateLimit": '"api";r=0;t=55'}, "a minute"),
        ({"Retry-After": "90"}, "2 minutes"),
        ({}, "5 minutes"),
        ({"RateLimit": "soon", "Retry-After": "Fri, 25 Dec 2026 23:59:59 GMT"}, "5 minutes"),
    ],
)
def test_hugging_faces_limit_says_how_long_it_lasts(monkeypatch, headers, wait):
    # "Hugging Face is rate limiting requests. Try again in a minute." That was mostly too soon.
    refusal = requests.Response()
    refusal.status_code = 429
    refusal.headers.update(headers)
    monkeypatch.setattr(model_hub.hang_up, "get", lambda *a, **k: refusal)
    model_hub.clear_cache()
    with pytest.raises(model_hub.HubError) as told:
        model_hub.find("qwen")
    assert str(told.value) == (
        "Hugging Face has had too many requests from your internet connection. "
        f"Try again in {wait}."
    )


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_name_that_does_not_exist_is_no_question_of_a_licence(monkeypatch, status):
    # "unsloth/Qwen3-0.6-GGUF", a slip for Qwen3-0.6B: Hugging Face says 401 to somebody without an
    # account, and the app said that the repository was gated.
    refusal = requests.Response()
    refusal.status_code = status
    monkeypatch.setattr(model_hub.hang_up, "get", lambda *a, **k: refusal)
    model_hub.clear_cache()
    with pytest.raises(model_hub.NoSuchRepo, match="no such repository .*, or it is private"):
        model_hub.repository("unsloth/Qwen3-0.6-GGUF")


def test_a_file_is_as_large_as_what_its_download_fetches(monkeypatch):
    # Muse Glimmer 1.5, Dec 2026: "15.7 GB" in the list, 19.5 GB in the download bar. The part
    # that reads images comes along, one of them, and it takes its place on the graphics card.
    tree = _tree(
        ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 15_686_273_120),
        ("BF16/Muse-Glimmer-1.5-30B-BF16-00001-of-00002.gguf", 49_000_000_000),
        ("BF16/Muse-Glimmer-1.5-30B-BF16-00002-of-00002.gguf", 6_000_000_000),
        ("mmproj-F16.gguf", 3_852_786_720),
        ("mmproj-F32.gguf", 7_700_000_000),
    )
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    small, large = model_hub.hf_files("a/Muse-Glimmer-1.5-30B-GGUF")["quants"]

    assert small["size"] == 19_539_059_840
    fetched = model_hub.split_files(large["model"])["parts"]
    assert large["size"] == sum(part["size"] for part in fetched) == 58_852_786_720


def test_the_part_that_reads_images_is_the_one_hugging_face_sends(monkeypatch):
    # Qwen/Qwen3-VL-4B-Instruct-GGUF and unsloth's, Dec 2026, with what `ollama pull` fetched of
    # them. "3.3 GB" in the list, 2.95 GB in the download bar.
    qwen = {"F16": 836, "Q8_0": 454}
    unsloth = {"BF16": 839, "F16": 836, "F32": 1661}
    sent = [
        (qwen, "Q4_K_M", 454),
        (qwen, "Q8_0", 454),
        (qwen, "F16", 836),
        (unsloth, "UD-Q4_K_XL", 836),
        (unsloth, "BF16", 839),
    ]
    for parts, quant, size in sent:
        tree = _tree(
            (f"Qwen3VL-4B-Instruct-{quant}.gguf", 2_497),
            *(
                (f"mmproj-Qwen3VL-4B-Instruct-{q}.gguf", megabytes)
                for q, megabytes in parts.items()
            ),
            unit=MB,
        )
        monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None, tree=tree: tree)
        model_hub.clear_cache()
        (row,) = model_hub.hf_files("a/Qwen3-VL-4B-Instruct-GGUF")["quants"]
        assert row["size"] == (2_497 + size) * MB, (parts, quant)


def test_draft_heads_are_not_quants_and_split_ones_are_recommended(monkeypatch):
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
        unit=MB,
    )
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    info = model_hub.hf_files("unsloth/Qwen4-35B-A3B-GGUF")

    assert [q["quant"] for q in info["quants"]] == ["UD-Q2_K_XL", "UD-Q4_K_M"]
    assert all(q["split"] for q in info["quants"])
    assert all("MTP/" not in f for q in info["quants"] for f in q["files"])
    # Split models download too, since Cagentic fetches the parts itself.
    assert info["recommended"] == "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"


def test_an_untagged_single_file_pulls_the_bare_repo(monkeypatch):
    monkeypatch.setattr(
        model_hub, "_hf_get", lambda path, params=None: _tree(("ggml-model.gguf", 5))
    )
    info = model_hub.hf_files("a/b")
    assert [q["model"] for q in info["quants"]] == ["hf.co/a/b:ggml-model.gguf"]


def test_a_quant_name_hugging_face_refuses_is_pulled_by_its_filename(monkeypatch):
    # Mete, Dec 2026: meta-models/Muse-Glimmer-1.5-30B-GGUF ships "…-Q4_K.gguf", and
    # hf.co/…:Q4_K failed with "The specified tag is not a valid quantization scheme".
    tree = _tree(
        ("Muse-Glimmer-1.5-30B-Q4_K.gguf", 14_600),
        ("Muse-Glimmer-1.5-30B-FP16.gguf", 56_000),
        ("Muse-Glimmer-1.5-30B-Q8_0.gguf", 30_000),
        ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 15_000),
        unit=MB,
    )
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)
    repo = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    models = {q["quant"]: q["model"] for q in model_hub.hf_files(repo)["quants"]}
    assert models == {
        "Q4_K": f"hf.co/{repo}:Muse-Glimmer-1.5-30B-Q4_K.gguf",
        "FP16": f"hf.co/{repo}:Muse-Glimmer-1.5-30B-FP16.gguf",
        "Q8_0": f"hf.co/{repo}:Q8_0",
        "UD-Q4_K_XL": f"hf.co/{repo}:UD-Q4_K_XL",
    }
    assert all(model_hub.valid_model_name(m) for m in models.values())


def _rows(monkeypatch, repo, *entries, unit=1):
    """What the page lists for a repository with these files, by label."""
    tree = _tree(*entries, unit=unit)
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)
    monkeypatch.setattr(model_hub, "_file_head", lambda repo, path: b"")
    model_hub.clear_cache()
    info = model_hub.hf_files(repo)
    rows = {q["label"]: q for q in info["quants"]}
    assert len(rows) == len(info["quants"])  # no two rows read the same
    assert len({q["model"].lower() for q in info["quants"]}) == len(info["quants"])
    return rows, info["recommended"]


def test_two_files_with_one_quant_are_two_models_not_a_broken_one(monkeypatch):
    # LiquidAI's two repositories (Dec 2026): the files that share "Q4_K_M" and "Q4_0" were
    # added up into one row that said "Can't download", and so were 1,784 others in 421 of
    # the 3,210 most used GGUF repositories. The recommendation then fell to something worse.
    repo = "LiquidAI/LFM2-350M-GGUF"
    rows, recommended = _rows(
        monkeypatch,
        repo,
        ("LFM2-350M-Q4_0.gguf", 219),
        ("LFM2-350M-Q4_K_M-hip-optimized.gguf", 254),
        ("LFM2-350M-Q4_K_M.gguf", 229),
        ("LFM2-350M-Q8_0.gguf", 379),
        unit=MB,
    )
    assert {label: q["model"] for label, q in rows.items()} == {
        "Q4_0": f"hf.co/{repo}:Q4_0",
        "Q4_K_M": f"hf.co/{repo}:Q4_K_M",
        "Q4_K_M-hip-optimized": f"hf.co/{repo}:LFM2-350M-Q4_K_M-hip-optimized.gguf",
        "Q8_0": f"hf.co/{repo}:Q8_0",
    }
    assert all(q["downloadable"] and len(q["files"]) == 1 for q in rows.values())
    assert rows["Q4_K_M"]["size"] == 229 * MB
    assert recommended == f"hf.co/{repo}:Q4_K_M"

    repo = "LiquidAI/LFM2.5-350M-GGUF"
    rows, recommended = _rows(
        monkeypatch,
        repo,
        ("LFM2.5-350M-Q4_0.gguf", 219),
        ("LFM2.5-350M-Q8_0.gguf", 379),
        ("LFM2.5-350M-QAD-Q4_0.gguf", 220),
        unit=MB,
    )
    # The endpoint gives ":Q4_0" to the first file by name that ends that way.
    assert rows["Q4_0"]["model"] == f"hf.co/{repo}:Q4_0"
    assert rows["QAD-Q4_0"]["model"] == f"hf.co/{repo}:LFM2.5-350M-QAD-Q4_0.gguf"
    assert recommended == f"hf.co/{repo}:Q4_0"


def test_a_model_kept_whole_and_in_parts_is_listed_once(monkeypatch):
    # Qwen/Qwen2.5-Coder-7B-Instruct-GGUF, a million downloads: each size is there as one
    # file and again in two. The three files together were "Can't download".
    repo = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
    name = "qwen2.5-coder-7b-instruct"
    rows, _ = _rows(
        monkeypatch,
        repo,
        (f"{name}-q2_k.gguf", 3_000),
        (f"{name}-q4_k_m-00001-of-00002.gguf", 4_000),
        (f"{name}-q4_k_m-00002-of-00002.gguf", 700),
        (f"{name}-q4_k_m.gguf", 4_700),
        (f"{name}-q5_0-00001-of-00002.gguf", 4_000),
        (f"{name}-q5_0-00002-of-00002.gguf", 1_300),
        unit=MB,
    )
    assert list(rows) == ["Q2_K", "Q4_K_M", "Q5_0"]
    assert rows["Q4_K_M"]["files"] == [f"{name}-q4_k_m.gguf"]
    assert rows["Q4_K_M"]["size"] == 4_700 * MB and rows["Q4_K_M"]["split"] is False
    # ":Q4_K_M" would be answered with the parts, which the endpoint refuses to serve.
    assert rows["Q4_K_M"]["model"] == f"hf.co/{repo}:{name}-q4_k_m.gguf"
    assert rows["Q5_0"]["split"] is True and rows["Q5_0"]["downloadable"] is True


def test_a_download_name_means_the_file_it_is_shown_for(monkeypatch):
    # Hugging Face gives a tag to the first file whose name ends that way, so ":F16" fetched
    # the BF16 file wherever a repository has both (unsloth/Llama-3.2-3B-Instruct-GGUF and
    # eight others of the 124 that were tried).
    repo = "unsloth/Llama-3.2-3B-Instruct-GGUF"
    name = "Llama-3.2-3B-Instruct"
    rows, _ = _rows(
        monkeypatch,
        repo,
        (f"{name}-BF16.gguf", 6_430),
        (f"{name}-F16.gguf", 6_430),
        (f"{name}-Q4_K_M.gguf", 2_020),
        (f"{name}-MTP-Q4_K_M.gguf", 2_100),
        unit=MB,
    )
    assert rows["BF16"]["model"] == f"hf.co/{repo}:BF16"
    assert rows["F16"]["model"] == f"hf.co/{repo}:{name}-F16.gguf"
    assert rows["Q4_K_M"]["model"] == f"hf.co/{repo}:Q4_K_M"
    assert rows["MTP-Q4_K_M"]["model"] == f"hf.co/{repo}:{name}-MTP-Q4_K_M.gguf"


def test_what_a_broken_upload_left_behind_is_not_added_to_the_model(monkeypatch):
    # MaziyarPanahi/Mixtral-8x22B-Instruct-v0.1-GGUF: a first part of six and of eight beside
    # the seven that are the model.
    parts = [(f"M.fp16-{n:05d}-of-00007.gguf", 40) for n in range(1, 8)]
    rows, _ = _rows(
        monkeypatch,
        "a/M-GGUF",
        ("M.fp16-00001-of-00006.gguf", 40),
        *parts,
        ("M.fp16-00001-of-00008.gguf", 40),
    )
    assert rows["FP16"]["files"] == [path for path, _ in parts]
    assert rows["FP16"]["downloadable"] is True


def test_several_models_in_one_repository_are_told_apart(monkeypatch):
    rows, _ = _rows(
        monkeypatch,
        "CohereLabs/tiny-aya-GGUF",
        ("tiny-aya-earth-Q4_K_M.gguf", 2_100),
        ("tiny-aya-fire-Q4_K_M.gguf", 2_100),
        ("tiny-aya-fire-Q8_0.gguf", 3_600),
    )
    assert list(rows) == ["earth-Q4_K_M", "fire-Q4_K_M", "fire-Q8_0"]
    assert rows["fire-Q4_K_M"]["files"] == ["tiny-aya-fire-Q4_K_M.gguf"]


@pytest.mark.parametrize(
    "files, models",
    [
        # bartowski and unsloth: the data a quantizer works from, which is no model at all.
        (
            {
                "Qwen3.8-27B-Q4_K_M.gguf": 17,
                "Qwen3.8-27B-imatrix.gguf": 0.01,
                "V2/imatrix_micro3.gguf": 1.2,
            },
            ["Q4_K_M"],
        ),
        # Xylolabs names that data after the size it was made for.
        (
            {"M-2B-Q4_K_M.gguf": 1.34, "M-2B-Q4_K_M.imatrix.gguf": 0.002, "M-2B-Q8_0.gguf": 2},
            ["Q4_K_M", "Q8_0"],
        ),
        # Draft heads by every name they go by (ggml-org/gpt-oss-20b, unsloth/Inkling-2-Mini).
        (
            {
                "gpt-oss-20b-MXFP4.gguf": 12.1,
                "eagle3-gpt-oss-20b-Q8_0.gguf": 0.9,
                "dspark/dspark-gpt-oss-20b-BF16.gguf": 0.65,
                "gpt-oss-20b-DFlash2-Q8_0.gguf": 1.6,
                "gpt-oss-20b-Uncensored-draft-Q8_0.gguf": 3.1,
            },
            ["MXFP4"],
        ),
        # Adapters and steering vectors only change a model somebody already has.
        (
            {
                "Qwen4-35B-A3B-Q4_K_M.gguf": 35,
                "Qwen4-35B-A3B-lora-F16.gguf": 0.05,
                "lora/Qwen4-35B-A3B.gguf": 0.1,
                "refusal-directions/Qwen4-refusal-direction.gguf": 0.001,
                "patch-unsloth/Qwen4-35B-A3B-patch-all-0.gguf": 13,
            },
            ["Q4_K_M"],
        ),
        # The parts of a model that sees or speaks (LiquidAI, OpenBMB, antirez).
        (
            {
                "LFM2.5-Audio-1.5B-Q4_0.gguf": 0.7,
                "LFM2.5-Audio-1.5B-F16.gguf": 2.34,
                "tokenizer-LFM2.5-Audio-1.5B-F16.gguf": 0.14,
                "vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf": 0.11,
                "vision/LFM2.5-Audio-1.5B-vision-F16.gguf": 0.2,
                "token2wav-gguf/flow_extra.gguf": 0.01,
            },
            ["Q4_0", "F16"],
        ),
        # Tables of n-grams, as large as a model and useless without one (dealignai).
        (
            {
                "Qwen4-35B-A3B-IQ2_XS-PLE.gguf": 24,
                "Qwen4-35B-A3B-Q4_K_M.gguf": 35,
                "engram/Qwen4-35B-A3B-engram-BF16.gguf": 41,
                "Qwen4-35B-A3B-PLE-Q4.gguf": 11.5,
                "ngram-hotswap/Qwen4-35B-A3B-ngramQ--4_0-00002-of-00002.gguf": 11.5,
            },
            ["IQ2_XS-PLE", "Q4_K_M"],
        ),
        # "MTP" is a head by itself or a whole model that kept its own; only the size tells.
        (
            {
                "V4-Flash-IQ1_S.gguf": 60,
                "V4-Flash-IQ1_S-mtp.gguf": 62,
                "V4-Flash-BF16.gguf": 540,
                "V4-Flash-MTP-Q4_K_M.gguf": 3.8,
            },
            ["IQ1_S", "IQ1_S-mtp", "BF16"],
        ),
        # A small model of its own in a collection, and a name that doesn't say how small it is
        # (antirez/deepseek-v4-gguf).
        (
            {"granite-vision-5.0-4b-Q4_K_M.gguf": 2.1, "gemma-4-31b-it-Q4_K_M.gguf": 18.8},
            ["granite-vision-5.0-4b-Q4_K_M", "gemma-4-31b-it-Q4_K_M"],
        ),
        (
            {
                "V4-Flash-Vision-Encoder.gguf": 0.9,
                "V4-Flash-chat-v2-imatrix.gguf": 87,
                "V4-Flash-BF16.gguf": 540,
            },
            ["chat-v2-imatrix", "BF16"],
        ),
        # What a quantizer worked from, uploaded before the files that were made with it
        # (mradermacher/Voidspark-26B-A4B-i1-GGUF).
        ({"Voidspark-26B-A4B.imatrix.gguf": 0.02}, []),
        ({"imatrix.gguf": 0.02, "Holo-3.1-35B-A3B-Q4_K_M.gguf": 22}, ["Q4_K_M"]),
        # The words that a model knows, without the model: "Recommended for this computer" was all
        # there is in Kuberwastaken/Kimi-K3-GGUF.
        ({"Kimi-K3-tokenizer.gguf": 0.9}, []),
        ({"ggml-vocab.gguf": 0.01, "Tokenizer-Free-7B-Q4_K_M.gguf": 4}, ["Q4_K_M"]),
        # A kind of helper that no list knows yet is still named after its model and tiny beside
        # it (unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF). A distilled model isn't one.
        (
            {
                "Super-VL-120B-UD-IQ1_M.gguf": 46,
                "Super-VL-120B-Q8_0.gguf": 131,
                "LiLiCorr/lilicorr-Super-VL-120B-Q4_K_M.gguf": 4,
            },
            ["UD-IQ1_M", "Q8_0"],
        ),
        (
            {"DeepSeek-R1-Distill-7B-Q4_K_M.gguf": 4.7, "DeepSeek-R1-Q4_K_M.gguf": 404},
            ["Distill-7B-Q4_K_M", "Q4_K_M"],
        ),
        # A word every file has is the model's name, whatever its size.
        (
            {"granite-vision-5.0-4b-Q2_K.gguf": 1.4, "granite-vision-5.0-4b-bf16.gguf": 6.8},
            ["Q2_K", "BF16"],
        ),
    ],
)
def test_only_models_to_chat_with_are_offered(monkeypatch, files, models):
    rows, _ = _rows(monkeypatch, "a/b-GGUF", *((p, int(s * GB)) for p, s in files.items()))
    assert list(rows) == models


def test_a_file_that_is_not_offered_still_decides_what_a_tag_means(monkeypatch):
    # peasantsmith/GLM-5.3-Flash-Maya-GGUF: Hugging Face hands out the draft head for
    # ":Q4_K_M", because it comes first and it doesn't know what "DFlash2" is.
    rows, _ = _rows(
        monkeypatch,
        "a/GLM-GGUF",
        ("DFlash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", GB),
        ("GLM-5.3-Flash-Maya-Q4_K_M.gguf", 90 * GB),
    )
    assert rows["Q4_K_M"]["model"] == "hf.co/a/GLM-GGUF:GLM-5.3-Flash-Maya-Q4_K_M.gguf"


def test_a_model_in_a_folder_is_offered_like_any_other(monkeypatch):
    # Hugging Face takes the end of a file's name as a tag, but gives out only the first file
    # with that ending. The others (Belluxx/base-models-lib, tracinginsights/tif1-lfm3-runs) and
    # names it can't take at all used to be left out of the list without a word.
    rows, _ = _rows(
        monkeypatch,
        "a/lib",
        ("yi/Yi-1.5-6B-Q8_0.gguf", 6),
        ("llama/Llama-3-8B-Q8_0.gguf", 8),
        ("v1/gguf/model-Q4_0.gguf", 1),
        ("v2/gguf/model-Q4_0.gguf", 2),
        ("refused/Yi-1.5-34B-UD-Q8_K_L.gguf", 34),
        unit=GB,
    )
    names = {label: (q["model"].partition(":")[2], q["direct"]) for label, q in rows.items()}
    assert names == {
        "v1/model-Q4_0": ("Q4_0", True),
        "v2/model-Q4_0": ("v2-model-Q4_0", False),
        "Yi-1.5-6B-Q8_0": ("Yi-1.5-6B-Q8_0", True),
        "Llama-3-8B-Q8_0": ("Q8_0", True),
        "Yi-1.5-34B-UD-Q8_K_L": ("Yi-1.5-34B-UD-Q8_K_L", False),
    }
    assert all(q["downloadable"] for q in rows.values())


def test_what_ollama_cannot_fetch_by_itself_cagentic_does(monkeypatch):
    tree = [
        {"type": "file", "path": p, "size": s, "lfs": {"oid": f"{s:064x}", "size": s}}
        for p, s in {
            "v1/model-Q4_0.gguf": 1,
            "v2/model-Q4_0.gguf": 2,
            # One part of one (3 repositories have such files): refused like any split model.
            "Tiny-Q8_0-00001-of-00001.gguf": 3,
        }.items()
    ]
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    def parts(tag):
        found = model_hub.split_files(f"hf.co/a/b:{tag}")
        return found and [part["path"] for part in found["parts"]]

    by_file = {q["files"][0]: q for q in model_hub.hf_files("a/b")["quants"]}
    assert [q["split"] for q in by_file.values()] == [False] * 3  # nothing says "1 files"
    for path in ("v2/model-Q4_0.gguf", "Tiny-Q8_0-00001-of-00001.gguf"):
        assert parts(by_file[path]["model"].partition(":")[2]) == [path]
    assert parts("Q4_0") is None  # Hugging Face hands out the first one


def test_a_pasted_address_of_a_file_downloads_that_file(monkeypatch):
    # "….gguf" is a tag for Hugging Face only where the file isn't in a folder and is a whole
    # model. For any other the address failed with "not a valid quantization scheme".
    tree = _tree(
        ("Tiny-7B-Q4_K_M.gguf", 4),
        ("UD-Q8_0/Tiny-7B-UD-Q8_0-00001-of-00002.gguf", 5),
        ("UD-Q8_0/Tiny-7B-UD-Q8_0-00002-of-00002.gguf", 3),
        ("more/Tiny 7B (long)-Q6_K.gguf", 6),
        ("en/Same-7B-Q5_K_M.gguf", 5),
        ("fr/Same-7B-Q5_K_M.gguf", 5.1),
        unit=GB,
    )
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    def parts(path):
        name = model_hub.clean_model_name(f"https://huggingface.co/a/b/blob/main/{quote(path)}")
        assert model_hub.valid_model_name(name)
        found = model_hub.split_files(name)
        return found and [part["path"] for part in found["parts"]]

    whole, first, second, odd, *same = (f["path"] for f in tree)
    assert parts(whole) is None  # Ollama can
    assert parts(first) == parts(second) == [first, second]
    assert parts(odd) == [odd]
    assert parts(same[0]) is None  # which of the two, the name doesn't say


def test_no_download_name_is_longer_than_ollama_takes(monkeypatch):
    # Ollama refuses a tag of more than 80 characters as an "invalid model name".
    long = "Qwen3.8-27B-" + "Heretic-Uncensored-" * 4
    rows, _ = _rows(
        monkeypatch,
        "a/b-GGUF",
        (f"{long}NEO-MAX-Q4_K_M.gguf", 17),
        (f"{long}LOW-MAX-Q4_K_M.gguf", 16),
        (f"{long}LOW-MAX-Q5_K_P.gguf", 19),
        unit=GB,
    )
    tags = {label: q["model"].partition(":")[2] for label, q in rows.items()}
    assert tags == {
        "LOW-MAX-Q4_K_M": "Q4_K_M",
        "NEO-MAX-Q4_K_M": "NEO-MAX-Q4_K_M",
        "LOW-MAX-Q5_K_P": "LOW-MAX-Q5_K_P",
    }
    assert [q["direct"] for q in rows.values()] == [True, True, False]


def _shared_table_repo(monkeypatch, says):
    """ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF. *says*: which part each table's header claims."""
    asked = []

    def part_number(repo, path):
        asked.append(path)
        return says.get(path, (0, 0))

    monkeypatch.setattr(model_hub, "_part_number", part_number)
    rows, recommended = _rows(
        monkeypatch,
        "a/Qwen4-GGUF",
        ("Qwen4-35B-IQ2_S-00001-of-00002.gguf", 13 * GB),
        ("Qwen4-35B-Q4_K_M-00001-of-00002.gguf", 20 * GB),
        ("ngram/Qwen4-35B-ngram-BF16.gguf", 41 * GB),
        ("ngram/Qwen4-35B-ngram-Q8_0.gguf", 22 * GB),
    )
    return rows, recommended, asked


def test_a_last_part_shared_by_all_sizes_completes_each_of_them(monkeypatch):
    # The most used GGUF repository of all (7 million downloads in Dec 2026) keeps the second
    # half of every size once, in a folder. Each size was "Can't download".
    small, large = "ngram/Qwen4-35B-ngram-Q8_0.gguf", "ngram/Qwen4-35B-ngram-BF16.gguf"
    rows, recommended, _ = _shared_table_repo(monkeypatch, {small: (2, 2), large: (2, 2)})

    assert {label: (q["size"], q["files"][1:]) for label, q in rows.items()} == {
        "IQ2_S": (35 * GB, [small]),
        "Q4_K_M": (42 * GB, [small]),
    }
    assert all(q["downloadable"] and not q["direct"] and q["split"] for q in rows.values())
    assert recommended == rows["Q4_K_M"]["model"]
    parts = model_hub.split_files(rows["IQ2_S"]["model"])["parts"]
    assert [p["path"] for p in parts] == ["Qwen4-35B-IQ2_S-00001-of-00002.gguf", small]


def test_a_table_that_is_not_the_last_part_completes_nothing(monkeypatch):
    # Tables for other programs look the same by name. Only the file itself can tell.
    small, large = "ngram/Qwen4-35B-ngram-Q8_0.gguf", "ngram/Qwen4-35B-ngram-BF16.gguf"
    rows, recommended, asked = _shared_table_repo(monkeypatch, {small: (1, 1)})
    assert not any(q["downloadable"] for q in rows.values()) and recommended == ""
    assert sorted(asked) == [large, small]  # each once, not once per size

    rows, _, _ = _shared_table_repo(monkeypatch, {large: (2, 2)})
    assert rows["IQ2_S"]["files"][1:] == [large]


def _pages(monkeypatch, pages):
    """Hugging Face answering a file list in *pages*, each naming the address of the next."""
    asked = []

    def get(url, params=None, **_kw):
        asked.append(url)
        at = int(url.partition("cursor=")[2] or 0)
        more = at + 1 < len(pages)
        links = {"next": {"url": f"{url.partition('?')[0]}?cursor={at + 1}"}} if more else {}
        body = pages[at]
        return SimpleNamespace(status_code=200, links=links, json=lambda: body, headers={})

    monkeypatch.setattr(model_hub.hang_up, "get", get)
    model_hub.clear_cache()
    return asked


def test_a_long_file_list_is_read_to_its_end(monkeypatch):
    # Hugging Face lists 1,000 files at a time. In tracinginsights/tif1-lfm3-runs (22,856 of
    # them) 78 of the 81 models lay behind the first page.
    listing = [_tree((f"run{n}/model-{n}-Q4_0.gguf", n + 1)) for n in range(3)]
    asked = _pages(monkeypatch, listing)
    assert [q["size"] for q in model_hub.hf_files("a/runs")["quants"]] == [1, 2, 3]
    assert len(asked) == 3

    # A repository that never ends is still answered.
    asked = _pages(monkeypatch, [_tree((f"model-{n}-Q4_0.gguf", n)) for n in range(200)])
    assert model_hub.hf_files("a/endless")["quants"]
    assert len(asked) <= 40


def test_only_the_first_page_of_a_search_is_read(monkeypatch):
    asked = _pages(monkeypatch, [[{"id": "a/b-GGUF"}], [{"id": "a/c-GGUF"}]])
    assert [r["id"] for r in model_hub.search_hf("b")] == ["a/b-GGUF"]
    assert len(asked) == 1


def test_the_layers_of_a_model_are_not_offered_one_by_one(monkeypatch):
    layers = [(f"layers/layer-{n:03}.gguf", 1_400_000_000) for n in range(48)]
    rows, recommended = _rows(monkeypatch, "a/GLM-layers", ("shared/metadata.gguf", 9), *layers)
    assert (rows, recommended) == ({}, "")
    # Somebody's whole model beside them is one.
    rows, _ = _rows(monkeypatch, "a/GLM-b", ("GLM-Q4_K_M.gguf", 60_000_000_000), *layers)
    assert list(rows) == ["Q4_K_M"]


def test_only_a_set_with_a_missing_part_cannot_be_downloaded(monkeypatch):
    rows, recommended = _rows(
        monkeypatch,
        "a/b-GGUF",
        ("b-Q4_K_M-00001-of-00003.gguf", 10),
        ("b-Q4_K_M-00003-of-00003.gguf", 10),
        ("b-v2-Q4_K_M-00001-of-00002.gguf", 10),
        ("b-v2-Q4_K_M-00002-of-00002.gguf", 10),
    )
    assert {label: q["downloadable"] for label, q in rows.items()} == {
        "Q4_K_M": False,
        "v2-Q4_K_M": True,
    }
    assert recommended == rows["v2-Q4_K_M"]["model"]


def test_files_in_a_format_nobody_reads_any_more_are_left_out(monkeypatch):
    # bartowski made these three for years, and llama.cpp dropped them in 2024: it makes them
    # from Q4_0 now, while it loads. They had a green "Runs well", and after the download came
    # 'unsupported tensor "blk.0.attn_k.weight" size overflows'.
    repo = "bartowski/SmolLM2-135M-Instruct-GGUF"
    old = [(f"SmolLM2-135M-Instruct-Q4_0_{n}.gguf", 91_000_000) for n in ("4_4", "4_8", "8_8")]
    rows, _ = _rows(monkeypatch, repo, ("SmolLM2-135M-Instruct-Q4_0.gguf", 91_000_000), *old)
    assert list(rows) == ["Q4_0"]
    # Where there is nothing else, they are shown, and `Gateway.hub_files` says why not.
    rows, _ = _rows(monkeypatch, repo, *old)
    assert sorted(rows) == ["Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8"]


def test_a_file_far_too_small_for_its_name_is_not_that_model(monkeypatch):
    # Steering vectors, a "refusal direction" and pieces for an engine of its own, each offered
    # as a 35B model that "Runs well" (all three are real repositories of Dec 2026).
    repo = "Cudecnik/Qwen4-35B-A3B-steering-matrix"
    assert _rows(monkeypatch, repo, ("vectors/lang/ar/greedy.raw.gguf", 0.3 * MB))[0] == {}
    rows, _ = _rows(
        monkeypatch,
        "EldanRing/Winnow-12B",
        ("gguf/Winnow-12B-Q8_0.gguf", 12_700 * MB),
        ("gguf/Gemma-4-12B-IT-Assistant-BF16.gguf", 861 * MB),
        ("gguf/Qwen3-0.6B-Q4_K_M.gguf", 397 * MB),  # small, and says so
    )
    assert sorted(m["files"][0] for m in rows.values()) == [
        "gguf/Qwen3-0.6B-Q4_K_M.gguf",
        "gguf/Winnow-12B-Q8_0.gguf",
    ]
    # Packed as tightly as models get.
    assert _rows(monkeypatch, "a/b", ("Bonsai-27B-Q1_0.gguf", 3_800 * MB))[0]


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
    assert len(results) == 1 and results[0].pop("weight")() == (0, 0)
    assert results[0] == {
        "id": "bartowski/Qwen-GGUF",
        "base": "",
        "changed": False,
        "author": "bartowski",
        "name": "Qwen-GGUF",
        "downloads": 12,
        "likes": 3,
        "created": "",
        "updated": "",
        "pipeline": "image-text-to-text",
        "gated": False,
        "architecture": "",
        "context_length": 32768,
        "completes": False,
        "read_whole": True,
        "vision": True,
        "cannot_chat": "",
        "for_magnitude": False,
        "helper": False,
    }


def _found(repo, *files, purpose="", tags=(), context=0, downloads=0, **gguf):
    """A search result as Hugging Face sends it."""
    return {
        "id": repo,
        "downloads": downloads,
        "pipeline_tag": purpose or None,
        "tags": ["gguf", *tags],
        "gguf": {**gguf, "context_length": context},
        "siblings": [{"rfilename": name} for name in ("README.md", *files)],
    }


def _hugging_face(monkeypatch, *repos, asked=None):
    """Hugging Face with these repositories, which answers as it did in December 2026.

    Every word that is asked for has to be somewhere in the name, whatever stands between them; a
    colon finds nothing. *asked* collects the questions.
    """

    def answer(path, params=None):
        ask = dict(params or [])
        if asked is not None:
            asked.append(ask.get("search", path))
        if path != "/models":
            for repo in repos:
                if path.lower() == f"/models/{repo['id']}".lower():
                    return repo
            raise model_hub.HubError("This repository is private or gated on Hugging Face.")
        needs = [value for key, value in params if key == "filter"]
        if "author" in ask:
            return [repo for repo in repos if repo["id"].startswith(ask["author"] + "/")]
        words = re.split(r"[ _/-]+", ask.get("search", "").lower())
        found = [
            repo
            for repo in repos
            if all(need in repo["tags"] or need == repo["pipeline_tag"] for need in needs)
            and all(word in repo["id"].lower() for word in words)
        ]
        by = ask["sort"] if ask["sort"] != "trendingScore" else "trend"
        return sorted(found, key=lambda repo: repo.get(by) or 0, reverse=True)

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", answer)


CHATS = [
    _found("a/Qwen3-8B-GGUF", "q-Q4_K_M.gguf", purpose="text-generation", context=9),
    # Models that read images, listen or translate answer in words all the same.
    _found("a/gemma-4-GGUF", "g-Q4_K_M.gguf", "mmproj-F16.gguf", purpose="any-to-any", context=9),
    _found("a/Hy-MT3-GGUF", "h-Q4_K_M.gguf", purpose="translation", context=9),
    # Nobody said what it is for, and the file Hugging Face looked at goes with the model.
    _found("a/Total-9B-GGUF", "t-Q4_K_M.gguf", context=9, architecture="qwen35"),
    _found("a/Coder-MTP-GGUF", "mmproj.gguf", "c-Q4_K_M.gguf", architecture="clip"),
    _found("a/X-GGUF", "lora/x.gguf", "x-Q4_K_M.gguf", purpose="text-generation", tags=["lora"]),
    _found("a/L3-8B-Stheno-GGUF", "L3-8B-Stheno-Q4_K_M.gguf"),
    _found("a/Voice-Actor-12B-GGUF", "v-Q4_K_M.gguf", tags=["conversational"], context=9),
    _found("a/genesis", "g-00001-of-00002.gguf", purpose="text-generation", architecture="qwen35"),
    _found("a/Layer-8B-GGUF", "layer-8b-Q4_K_M.gguf", "layer-8b-Q8_0.gguf", context=9),
]
CANNOT_CHAT = [
    (_found("a/neutts-mini-1", "n-Q4_0.gguf", purpose="text-to-speech"), "speech"),
    (_found("a/Orpheus-GGUF", "o-Q4_0.gguf", purpose="text-to-speech", context=9), "speech"),
    (_found("a/whisper-GGUF", "w-Q8_0.gguf", purpose="automatic-speech-recognition"), "speech"),
    (_found("a/Qwen3-TTS-GGUF", "t-Q8_0.gguf", architecture="qwen3tts", context=9), "speech"),
    (_found("a/Z3", "z.gguf", purpose="any-to-any", tags=["text-to-speech"], context=9), "speech"),
    (_found("a/YuE2-GGUF", "y-Q8_0.gguf", architecture="mert2", tags=["music"]), "sound"),
    # These two are written down like language models.
    (_found("a/MiniMax-Music3-GGUF", "m-Q8_0.gguf", architecture="qwen3", context=9), "sound"),
    (_found("a/ACE-Step", "step-Q8_0.gguf", architecture="acestep-lm", context=9), "sound"),
    (_found("a/Qwen-Image-GGUF", "i-Q4_K_M.gguf", purpose="text-to-image"), "pictures"),
    (_found("a/MiniMax-H3-GGUF", "h-Q4_K_M.gguf", purpose="image-text-to-video"), "pictures"),
    (_found("a/FLUX.1-schnell-gguf", "flux1-q4_0.gguf", tags=["stable-diffusion.cpp"]), "pictures"),
    (_found("a/Wan2.2-I2V-GGUF", "wan-Q4_K_M.gguf", architecture="wan"), "pictures"),
    (_found("a/Kimodo", "k-Q4_K.gguf", architecture="llm2vec", total=7 * GB), "Nothing here says"),
    (_found("a/Embed-GGUF", "e-Q8_0.gguf", purpose="feature-extraction", context=9), "text"),
    (_found("a/bge-GGUF", "b-Q8_0.gguf", architecture="bert", context=9), "text"),
    (_found("a/Qwen3-Embedding-GGUF", "e-Q8_0.gguf", architecture="qwen3", context=9), "text"),
    (_found("a/Rank-GGUF", "r-Q8_0.gguf", architecture="qwen3", context=9, pooling_type=4), "text"),
    # A purpose of chatting, taken over from the model that these go with.
    (_found("a/Fix-LoRA", "fix.gguf", purpose="text-generation", architecture="qwen4exp"), "part"),
    (_found("a/X-DFlash-GGUF", "dflash-x-Q8_0.gguf", purpose="text-generation", context=9), "part"),
    (_found("a/X-GGUF", "mmproj-F16.gguf", purpose="image-text-to-text"), "part"),
    (_found("a/X-i1-GGUF", "X.imatrix.gguf"), "part"),
    (
        _found("a/steer", "a.raw.gguf", purpose="text-generation", architecture="controlvector"),
        "part",
    ),
    (_found("a/X-loom", purpose="text-generation"), "no GGUF"),
    # Kimi K3 in 93 pieces, for programs that spread it over several computers. "Runs well" stood
    # at its layer 10 of 16 GB, with a button to download it (Dec 2026).
    (
        _found(
            "meshllm/Kimi-K3-UD-Q4_K_XL-layers",
            *("shared/common.gguf", "shared/metadata.gguf", "projectors/projector-00000.gguf"),
            *(f"layers/layer-{n:05}.gguf" for n in range(93)),
            purpose="text-generation",
            context=9,
        ),
        "layer by layer",
    ),
    (_found("a/G.LAYR", "o.gguf", *(f"blk-{n:05}.gguf" for n in range(48))), "layer by layer"),
    (
        _found("a/G-VQ", "body.gguf", *(f"layer-{n:02}-experts.gguf" for n in range(3, 78))),
        "layer by layer",
    ),
    # What guesses the next words for a larger model has that one's name, and its template.
    (
        _found(
            "a/gemma-4-12B-it-qat-MTP-GGUF",
            *("gemma-4-12B-it-qat-MTP-Q4_0.gguf", "gemma-4-12B-it-qat-MTP-Q8_0.gguf"),
            tags=["conversational"],
            architecture="gemma4-assistant",
            context=9,
        ),
        "part",
    ),
    # An adapter that somebody uploaded as the model.
    (
        _found(
            "a/llama-3-8b-bot",
            "llama-3-8b-bot-F16.gguf",
            architecture="llama",
            total=4e7,
            bos_token="<s>",
        ),
        "too small",
    ),
]


def test_only_models_to_chat_with_are_found(monkeypatch):
    # Trending showed speech, pictures and a 1M "LoRA" among the models, with nothing to tell
    # them apart. They download fine, and then can't answer.
    everything = [*CHATS, *(repo for repo, _ in CANNOT_CHAT)]
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: everything)
    found = model_hub.find("")
    assert [r["id"] for r in found["results"]] == [repo["id"] for repo in CHATS]
    assert not any(r["cannot_chat"] for r in found["results"])
    assert found["left_out"] == len(CANNOT_CHAT)


@pytest.mark.parametrize(("repo", "why"), CANNOT_CHAT)
def test_a_model_that_cannot_chat_is_found_by_its_full_name_and_says_so(monkeypatch, repo, why):
    _hugging_face(monkeypatch, repo)
    (found,) = model_hub.find(repo["id"].upper())["results"]
    assert why in found["cannot_chat"]
    by_name = model_hub.find(repo["id"].partition("/")[2])
    assert by_name == {"results": [], "left_out": 1}


def _build(repo, thousands, of="", born="2026-06", talks=True, **more):
    """A repository with a build of *of*, downloaded so many thousand times in a month."""
    tags = [f"base_model:quantized:{of}"] if of else []
    return {
        **_found(
            repo,
            f"{repo.partition('/')[2].removesuffix('-GGUF')}-Q4_K_M.gguf",
            tags=[*tags, *(["conversational"] if talks else [])],
            architecture="llama",
            context=9,
            downloads=thousands * 1000,
            **more,
        ),
        "createdAt": f"{born}-01T00:00:00.000Z",
    }


NEMOCHONK = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
# Some of what Hugging Face had in December 2026, with the downloads of that month.
SHELF = [
    _build("unsloth/Qwen4-35B-A3B-GGUF", 44440, "Qwen/Qwen4-35B-A3B", "2026-12"),
    _build("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", 18919, "Qwen/Qwen4-35B-A3B", "2026-12"),
    _build("ji-farthing/Qwen4-35B-A3B-ik-llama-GGUF", 47, "Qwen/Qwen4-35B-A3B", "2026-12"),
    _build("unsloth/Qwen3.5-9B-GGUF", 3923, "Qwen/Qwen3.5-9B", "2026-03"),
    _build("unsloth/Qwen3.5-4B-GGUF", 2458, "Qwen/Qwen3.5-4B", "2026-03"),
    _build("turintech/Qwen3.5-9B-Artemis-GGUF", 1904, "Qwen/Qwen3.5-9B", "2026-11"),
    _build("unsloth/Qwen3-4B-Instruct-2507-GGUF", 2354, "Qwen/Qwen3-4B-Instruct-2507", "2025-08"),
    _build("Qwen/Qwen3-4B-GGUF", 1551, "Qwen/Qwen3-4B", "2025-05"),
    _build("Qwen/Qwen3-8B-GGUF", 1258, "Qwen/Qwen3-8B", "2025-05"),
    _build("mradermacher/Qwen3-8B-Base-i1-GGUF", 8000, "Qwen/Qwen3-8B-Base", "2025-05", False),
    _build("bartowski/mlabonne_Qwen3-8B-abliterated-GGUF", 90, "mlabonne/Qwen3-8B-abliterated"),
    _build("unsloth/Qwen3-Coder-30B-A3B-GGUF", 1500, "Qwen/Qwen3-Coder-30B-A3B", "2025-08"),
    _build(
        "unsloth/DeepSeek-R1-Qwen3-8B-GGUF", 1900, "deepseek-ai/DeepSeek-R1-Qwen3-8B", "2025-06"
    ),
    _build("TheBloke/Mistral-7B-v0.2-GGUF", 174, "mistralai/Mistral-7B-v0.2", "2023-12"),
    _build("unsloth/Mistral-Small-3.2-24B-GGUF", 166, "mistralai/Mistral-Small-3.2-24B", "2025-06"),
    _build("bartowski/mistralai_Devstral-2-24B-GGUF", 185, "mistralai/Devstral-2-24B", "2025-12"),
    _build("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", 3249, NEMOCHONK, "2026-12"),
    _build("grokked-it/Mistral-5-Nano-95B-A7B-GGUF", 46, NEMOCHONK, "2026-12"),
    _build("detectivevoke/Mistral-5-Nano-Concise-GGUF", 48, NEMOCHONK, "2026-12"),
    _build("ambrosfitz/mistal_nemo_ap", 0),
    _build(
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        339,
        "meta-llama/Llama-3.1-8B-Instruct",
        "2024-07",
    ),
    _build("unsloth/Llama-4-Scout-17B-16E-GGUF", 82, "meta-llama/Llama-4-Scout-17B-16E", "2025-04"),
    _build(
        "NousResearch/Hermes-3-Llama-3.1-8B-GGUF",
        380,
        "NousResearch/Hermes-3-Llama-3.1-8B",
        "2024-08",
    ),
    _build("ggml-org/gpt-oss-20b-GGUF", 821, "openai/gpt-oss-20b", "2025-08"),
    _build("diablomike20/ChatGPT-Astra-6", 14, "Qwen/Qwen3.8-27B", "2026-10"),
    _build("meta-models/Muse-Glimmer-30B-GGUF", 196, "meta-models/Muse-Glimmer-30B", "2026-09"),
    _build(
        "meta-models/Muse-Glimmer-1.5-30B-GGUF", 1744, "meta-models/Muse-Glimmer-1.5-30B", "2026-11"
    ),
    _build("prism-ml/Bonsai-27B-GGUF", 130, "Qwen/Qwen3.6-27B", "2026-05"),
    _build("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", 1933, "Qwen/Qwen3.8-27B", "2026-12"),
    _build(
        "unsloth/gemma-4-E4B-it-GGUF", 2900, "google/gemma-4-E4B-it", purpose="image-text-to-text"
    ),
    _build(
        "unsloth/gemma-3-4b-it-GGUF",
        700,
        "google/gemma-3-4b-it",
        "2025-03",
        purpose="image-text-to-text",
    ),
]


@pytest.mark.parametrize(
    ("typed", "first"),
    [
        # The newest that people use before what programs from years ago still fetch every night.
        ("qwen", "Qwen4-35B-A3B Qwen3.5-9B Qwen3.5-4B"),
        ("mistral", "Mistral-Small-3.2-24B Mistral-7B-v0.2 mistralai_Devstral-2-24B"),
        # Not a 4B of another generation, and not a Qwen 4 with "llama" in its name.
        ("qwen 4", "Qwen4-35B-A3B Qwen4-35B-A3B-ik-llama Qwen4-35B-A3B-Uncensored"),
        ("llama 4", "Llama-4-Scout-17B-16E"),
        # The model itself, then relatives, then what only goes on with a text, then changed ones.
        (
            "qwen3 8b",
            "Qwen3-8B DeepSeek-R1-Qwen3-8B Qwen3-8B-Base-i1 mlabonne_Qwen3-8B-abliterated",
        ),
        ("Qwen 3 8B Q4_K_M", "Qwen3-8B DeepSeek-R1-Qwen3-8B"),
        ("qwen3:8b", "Qwen3-8B DeepSeek-R1-Qwen3-8B"),
        ("qwen3.5 9b", "Qwen3.5-9B Qwen3.5-9B-Artemis"),
        ("qwen3 8b abliterated", "mlabonne_Qwen3-8B-abliterated"),
        # The name as it stands there.
        ("Qwen3-4B-GGUF", "Qwen3-4B Qwen3-4B-Instruct-2507"),
        ("qwen3 4b", "Qwen3-4B-Instruct-2507 Qwen3-4B"),
        # What is called after Llama comes before what was made from it under another name.
        ("llama", "Meta-Llama-3.1-8B-Instruct Llama-4-Scout-17B-16E Hermes-3-Llama-3.1-8B"),
        ("muse glimmer", "Muse-Glimmer-1.5-30B Muse-Glimmer-30B"),
        ("bonsai", "Ternary-Bonsai-2.5-27B Bonsai-27B"),
        ("gemma 4 4b", "gemma-4-E4B-it"),
        # What everybody calls it, what it is called there, and a slip of the finger.
        ("mistral 5 nano", "NemoChonk-Nano-95B-A7B-Preview Mistral-5-Nano-95B-A7B"),
        ("chatgpt", "gpt-oss-20b ChatGPT-Astra-6"),
        ("mistal", "Mistral-Small-3.2-24B Mistral-7B-v0.2"),
        ("mistral smal", "Mistral-Small-3.2-24B"),
        # What it can do.
        ("coding", "Qwen3-Coder-30B-A3B"),
        ("best model for coding", "Qwen3-Coder-30B-A3B"),
        ("vision", "gemma-4-E4B-it gemma-3-4b-it"),
        ("gemma 3 images", "gemma-3-4b-it"),
        ("qwen3 8b for coding", "Qwen3-8B"),
    ],
)
def test_a_search_begins_with_what_was_meant(monkeypatch, typed, first):
    _hugging_face(monkeypatch, *SHELF)
    names = [row["name"].removesuffix("-GGUF") for row in model_hub.find(typed)["results"]]
    assert names[: len(first.split())] == first.split()
    if typed in ("llama 4", "qwen 4"):  # and there is nothing else to be found
        assert len(names) == len(first.split())


def test_a_result_says_which_model_it_is_whoever_packed_it(monkeypatch):
    # So that the page can say of one from Ollama that it is here already.
    _hugging_face(monkeypatch, *SHELF)
    found = model_hub.find("qwen3 8b")["results"]
    assert found[0]["identity"] == model_hub.which_model("qwen3:8b") == "qwen3 8b"


def test_an_order_that_was_asked_for_is_kept(monkeypatch):
    _hugging_face(monkeypatch, *SHELF)
    loads = [row["downloads"] for row in model_hub.find("qwen3 8b", "downloads")["results"]]
    assert loads == sorted(loads, reverse=True) and len(loads) > 3


def test_a_search_goes_on_when_the_look_for_the_real_name_fails(monkeypatch):
    # "Mistral 5 Nano" takes a second question, and that one can meet the limit of Hugging Face.
    _hugging_face(monkeypatch, *SHELF)
    answer = model_hub._hf_get

    def limited(path, params=None):
        if any(NEMOCHONK in str(value) for _, value in params or []):
            raise model_hub.HubError("Hugging Face is rate limiting requests.")
        return answer(path, params)

    monkeypatch.setattr(model_hub, "_hf_get", limited)
    names = [row["name"] for row in model_hub.find("mistral 5 nano")["results"]]
    assert names == ["Mistral-5-Nano-95B-A7B-GGUF", "Mistral-5-Nano-Concise-GGUF"]


@pytest.mark.parametrize("typed", ["qwen3 8b", "Qwen/Qwen3-8B", "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M"])
def test_a_search_without_internet_says_so(monkeypatch, typed):
    # A full name had "No models found", as if it didn't exist.
    def unreachable(path, params=None):
        raise model_hub.HubError("Hugging Face could not be reached.")

    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", unreachable)
    with pytest.raises(model_hub.HubError, match="could not be reached"):
        model_hub.find(typed)


def test_a_model_that_is_no_gguf_brings_its_builds(monkeypatch):
    original = _found("Qwen/Qwen3-8B", purpose="text-generation")
    _hugging_face(monkeypatch, original, *SHELF)
    found = model_hub.find("https://huggingface.co/Qwen/Qwen3-8B")["results"]
    assert found[0]["id"] == "Qwen/Qwen3-8B-GGUF"
    assert "Qwen/Qwen3-8B" not in [row["id"] for row in found]


def _split(name, count):
    return [f"{name}-{part:05}-of-{count:05}.gguf" for part in range(1, count + 1)]


FLASH = "UD-{0}/DeepSeek-V4.1-Flash-1214-UD-{0}"
# Real repositories of December 2026 with some of their files: what a search says of the one that
# Hugging Face read (its numbers, size and architecture), what the smallest one really takes in GB,
# and what that allows to say.
WEIGHTS = [
    # Split, without a size in its name, and "1 bit" is 2.5 of them all in all.
    (
        *("DeepSeek-V4.1-Flash-1214-GGUF", 748.5, 698.8, "deepseek41"),
        [*_split(FLASH.format("IQ1_S"), 5), *_split(FLASH.format("Q4_K_XL"), 9), "MTP/x-Q8_0.gguf"],
        *(233.0, 140.3),
    ),
    # Its table of n-grams is no part of the "35B".
    (
        *("Qwen4-35B-A3B-GGUF", 56.4, 112.8, "qwen4exp"),
        ["Qwen4-35B-A3B-UD-IQ1_S.gguf", "Qwen4-35B-A3B-BF16.gguf", "mmproj-F16.gguf"],
        *(21.3, 10.5),
    ),
    # Made in four bits, so no file of it has more.
    (
        *("gpt-oss-20b-GGUF", 20.9, 13.8, "gpt-oss"),
        ["gpt-oss-20b-Q8_0.gguf", "gpt-oss-20b-F16.gguf"],
        *(12.1, 9.9),
    ),
    # Hugging Face read the file that guesses ahead, or a small one beside a split model.
    (
        *("Qwen4-35B-A3B-GGUF", 0.4, 0.8, "dflash"),
        ["DFlash/d.gguf", *_split("NVFP4/Qwen4-35B-A3B-NVFP4", 2)],
        *(43.9, 16.6),
    ),
    (
        *("Qwen4-35B-A3B-abliterated-UD-GGUF", 0.03, 0.07, "qwen4exp"),
        _split("UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS", 2),
        *(24.5, 8.3),
    ),
    # 17B is what works at a time.
    (
        *("Llama-4-Scout-17B-16E-GGUF", 107.8, 215.6, "llama4"),
        ["Llama-4-Scout-17B-16E-IQ1_S.gguf", "Llama-4-Scout-17B-16E-F16.gguf"],
        *(33.8, 20.2),
    ),
    # The only file, so it is known.
    ("loyal-6gb", 26.9, 6.2, "qwen35", ["loyal-6gb.gguf", "mmproj-loyal.gguf"], 6.2, 6.2),
    # Nothing tells: files of several models, and no architecture (it read a table of n-grams).
    ("assets-01", 56.4, 29.2, "qwen4exp", ["a/proj.gguf", "b/Dong-35B-Q3_K_M.gguf"], 0.9, 0),
    (
        *("DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", 196.6, 110.6, ""),
        _split("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S", 5),
        *(103.8, 0),
    ),
    # A small model that is named after the one it learned from.
    ("Qwen3-235B-Distill-GGUF", 8.2, 16.4, "qwen3", ["q-Q4_K_M.gguf", "q-BF16.gguf"], 5.0, 3.9),
]


@pytest.mark.parametrize(
    ("name", "numbers", "size", "kind", "files", "smallest", "least"),
    WEIGHTS,
    ids=[f"{case[0]} {case[3]}" for case in WEIGHTS],
)
def test_a_search_knows_what_the_smallest_file_takes_at_least(
    name, numbers, size, kind, files, smallest, least
):
    read = {"total": numbers * 1e9, "totalFileSize": size * 1e9, "architecture": kind}
    got, decent = model_hub._weight(name, read, files)
    assert got / 1e9 == pytest.approx(least, abs=0.1)
    assert got <= smallest * 1e9  # a "Too big" that is wrong is worse than none
    assert decent >= got


LAPTOP = model_hub.Here(Hardware(ram=16 * hardware.GB, gpu="Intel(R) UHD Graphics"))
BIG_PC = model_hub.Here(Hardware(ram=64 * hardware.GB, gpu="RTX 5080", vram=16 * hardware.GB))


def _deepseek(monkeypatch):
    def build(author, model, thousands, billions, bits, *files):
        read = {"total": billions * 1e9, "totalFileSize": billions * 1e9 * bits / 8}
        found = _build(f"{author}/{model}-GGUF", thousands, f"deepseek-ai/{model}", **read)
        return {**found, "siblings": [{"rfilename": name} for name in files]}

    _hugging_face(
        monkeypatch,
        build("unsloth", "DeepSeek-R1", 900, 671, 16, "R1-IQ1_S.gguf", "R1-BF16.gguf"),
        # Its smallest file could load on the big one, but none that is still worth having.
        build("unsloth", "DeepSeek-V4", 500, 284, 16, "V4-IQ1_S.gguf", "V4-BF16.gguf"),
        build("unsloth", "DeepSeek-Q-14B", 90, 14.8, 5, "Q-Q2_K.gguf", "Q-Q8_0.gguf"),
        build("deepseek-ai", "DeepSeek-7B", 9, 7.6, 16, "7B.gguf"),
        build("bartowski", "DeepSeek-7B", 8, 7.6, 5, "7B-Q4_0.gguf"),
    )


def test_a_search_says_what_is_too_big_before_it_is_opened(monkeypatch):
    _deepseek(monkeypatch)
    rows = {row["name"]: row for row in model_hub.find("", here=lambda: BIG_PC)["results"]}
    giant = rows["DeepSeek-R1-GGUF"]
    assert giant["fit"] == "no" and giant["unsupported"] == ""
    assert giant["fit_note"] == (
        "Needs at least 132 GB; this computer has 64 GB of memory and 16 GB on the graphics card"
    )
    # What one looks for is what runs well, and a click on each row was the way to learn it. It is
    # said where any file of that size does. 284 billion parameters take a look at the files.
    small = {name: row["fit"] for name, row in rows.items() if row is not giant}
    assert small == {
        "DeepSeek-V4-GGUF": "unknown",
        "DeepSeek-Q-14B-GGUF": "good",
        "DeepSeek-7B-GGUF": "good",
    }
    assert rows["DeepSeek-7B-GGUF"]["fit_note"] == "Fits your graphics card"
    # With the models on another computer nothing is known.
    away = model_hub.Here(Hardware(elsewhere=True))
    assert {row["fit"] for row in model_hub.find("", here=lambda: away)["results"]} == {"unknown"}


def test_what_runs_here_comes_before_what_is_more_popular(monkeypatch):
    _deepseek(monkeypatch)

    def order(typed, sort="trending", here=BIG_PC):
        found = model_hub.find(typed, sort, lambda: here)["results"]
        return [row["name"].split("-")[1] for row in found]

    assert order("deepseek") == ["Q", "7B", "R1", "V4"]
    assert order("deepseek", here=LAPTOP) == ["Q", "7B", "R1", "V4"]
    # Whoever writes the whole name wants that one, and whoever chooses an order gets it.
    assert order("DeepSeek-R1-GGUF")[0] == "R1"
    assert order("deepseek", "downloads") == ["R1", "V4", "Q", "7B"]


def test_a_build_that_fits_stands_for_one_that_does_not(monkeypatch):
    _deepseek(monkeypatch)

    def leader(here):
        rows = model_hub.find("deepseek 7b", here=lambda: here)["results"]
        return rows[0]["author"], rows[0]["fit"], [row["fit"] for row in rows[0]["variants"]]

    # The maker's has 16 bits, 15 GB: slow on the card's 16, where the other one runs well.
    assert leader(BIG_PC) == ("bartowski", "good", ["slow"])
    assert leader(LAPTOP) == ("bartowski", "slow", ["no"])


def test_a_part_of_a_model_says_nothing_about_the_model(monkeypatch):
    # antirez/deepseek-v4.1-flash-gguf, Dec 2026. Hugging Face read the part that sees, a kind that
    # Ollama doesn't know, and so none of the models beside it could run: they all can.
    eyes = {"architecture": "deepseek4-vision", "total": 485_268_480}
    files = ("DeepSeek-V4.1-Flash-Vision.gguf", "DeepSeek-V4.1-Flash-Q2.gguf")
    repo = {**_found("antirez/deepseek-v4.1-flash-gguf", *files), "gguf": eyes}
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: [repo])
    here = BIG_PC._replace(cannot_run=lambda kind, _repo: f"no {kind}")
    row = model_hub.find("deepseek", here=lambda: here)["results"][0]
    assert (row["unsupported"], row["fit_note"]) == ("", "")
    # What has the length of a conversation is a model, and one of these no Ollama knows yet.
    repo["gguf"] = {"architecture": "deepseek9", "context_length": 1048576}
    model_hub.clear_cache()
    row = model_hub.find("deepseek", here=lambda: here)["results"][0]
    assert row["unsupported"] == "no deepseek9"


def test_a_split_model_without_a_size_in_its_name_is_not_said_to_run_well(monkeypatch):
    # Kimi K3 on 26 December 2026: "Runs well" in the first row of the results, and 541 GB on its
    # page. Hugging Face had read the first of its parts, and that one holds next to nothing.
    parts = [f"UD-IQ1_S/Kimi-K3-UD-IQ1_S-{n:05}-of-00012.gguf" for n in range(1, 13)]
    first = {"architecture": "kimi3", "total": 2_100_000_000, "context_length": 1048576}
    giant = {**_found("unsloth/Kimi-K3-GGUF", *parts), "gguf": first}
    # Somebody's toy of that name says nothing about it either.
    toy = {**_found("somebody/Kimi-K3-GGUF", "Kimi-K3-Q4_K_M.gguf"), "gguf": first}
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: [giant, toy])
    rows = model_hub.find("kimi k3", here=lambda: BIG_PC)["results"]
    found = {row["author"]: row["fit"] for r in rows for row in (r, *r["variants"])}
    assert found == {"unsloth": "unknown", "somebody": "good"}
    # With its size in the name there is something to hold against what was read.
    named = [f"Qwen4-32B-Q4_K_M-{n:05}-of-00002.gguf" for n in (1, 2)]
    known = {**first, "total": 32_000_000_000, "architecture": "llama"}
    repo = {**_found("bartowski/Qwen4-32B-GGUF", *named), "gguf": known}
    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: [repo])
    assert model_hub.find("qwen4", here=lambda: BIG_PC)["results"][0]["fit"] == "slow"


def test_the_parts_of_a_model_that_cannot_run_are_not_said_to_run_well(monkeypatch):
    # Baekpica/MiniMax-M3.1-Flash-VQ-GGUF: two parts of a kind that no Ollama knows. Its page says
    # that, and once it had been open the row beside it said "Runs well".
    name, sees = "a/MiniMax-M3.1-Flash-VQ-GGUF", "image-text-to-text"
    repo = _found(name, "vision-bf16.gguf", "embed-tokens-bf16.gguf", purpose=sees)
    repo["gguf"] = {"architecture": "minimax_m3_vq", "total": 900_000_000}
    tree = _tree(("vision-bf16.gguf", 1.7), ("embed-tokens-bf16.gguf", 2.5), unit=GB)
    says = lambda path, params=None: tree if "/tree/" in path else [repo]  # noqa: E731
    monkeypatch.setattr(model_hub, "_hf_get", says)

    def fit(cannot_run) -> str:
        here = BIG_PC._replace(cannot_run=lambda kind, _repo: cannot_run)
        return model_hub.find("minimax", here=lambda: here)["results"][0]["fit"]

    model_hub.hf_files(repo["id"])
    assert fit("Ollama can't run this model yet") == "unknown"
    assert fit("") == "good"  # of a kind that it does know


def test_what_cannot_run_is_marked_and_comes_last(monkeypatch):
    _deepseek(monkeypatch)

    def cannot_run(architecture, repo):
        assert architecture == "llama"
        return "Ollama can't run this model yet: why" if "Q-14B" in repo else ""

    found = model_hub.find("deepseek", here=lambda: BIG_PC._replace(cannot_run=cannot_run))
    names = {row["name"]: row for row in found["results"]}
    assert list(names)[0] == "DeepSeek-7B-GGUF"
    marked = names["DeepSeek-Q-14B-GGUF"]
    assert marked["unsupported"] == marked["fit_note"] == "Ollama can't run this model yet: why"
    assert marked["fit"] == "unknown"

    # What is too big stays that, whatever an update of Ollama brings.
    nothing_runs = BIG_PC._replace(cannot_run=lambda *_: "why")
    found = model_hub.find("", here=lambda: nothing_runs)["results"]
    giant = next(row for row in found if row["name"] == "DeepSeek-R1-GGUF")
    assert (giant["fit"], giant["unsupported"]) == ("no", "why") and "132 GB" in giant["fit_note"]


def test_search_results_are_cached_briefly(monkeypatch):
    count = {"n": 0}

    def fake(path, params=None):
        count["n"] += 1
        return []

    monkeypatch.setattr(model_hub, "_hf_get", fake)
    model_hub.search_hf("llama")
    model_hub.search_hf("LLAMA")
    assert count["n"] == 1


# The page reads what is pasted by the same rules: `PASTED` in e2e/test_models_dialog.py.
TINY = "acme/Tiny-GGUF"
FOLDER = "UD-Q8_0/Tiny-UD-Q8_0-00001-of-00002.gguf"
PASTED: dict[str, dict] = {
    # A Hugging Face page, as it is copied from a browser, a chat or a post.
    "https://huggingface.co/acme/Tiny-GGUF": {"hub": TINY, "file": ""},
    "https://huggingface.co/acme/Tiny-GGUF/tree/main": {"hub": TINY, "file": ""},
    "HTTPS://www.HuggingFace.co/acme/Tiny-GGUF/?library=ollama": {"hub": TINY, "file": ""},
    "<https://hf.co/acme/Tiny-GGUF>,": {"hub": TINY, "file": ""},
    "Try https://huggingface.co/acme/Tiny-GGUF.": {"hub": TINY, "file": ""},
    "[Tiny, 4 bits](https://huggingface.co/acme/Tiny-GGUF)": {"hub": TINY, "file": ""},
    "huggingface.co/acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "hf://acme/Tiny-GGUF/Tiny-Q8_0.gguf": {"hub": TINY, "file": "Tiny-Q8_0.gguf"},
    # Magnitude's name for a file there.
    "hf:acme/Tiny-GGUF/Tiny-Q8_0.gguf": {"hub": TINY, "file": "Tiny-Q8_0.gguf"},
    "https://huggingface.co/acme/Tiny-GGUF/resolve/main/Tiny-Q8_0.gguf?download=true": {
        "hub": TINY,
        "file": "Tiny-Q8_0.gguf",
    },
    f"https://huggingface.co/acme/Tiny-GGUF/blob/main/{FOLDER}": {"hub": TINY, "file": FOLDER},
    "https://huggingface.co/acme/Tiny-GGUF?show_file_info=Tiny-Q8_0.gguf": {
        "hub": TINY,
        "file": "Tiny-Q8_0.gguf",
    },
    f"huggingface.co/acme/Tiny-GGUF?show_file_info={FOLDER.replace('/', '%2F')}": {
        "hub": TINY,
        "file": FOLDER,
    },
    # The commands its pages offer to copy, with or without the prompt in front.
    "ollama run hf.co/acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "$ docker model run hf.co/acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "llama-server -hf acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "llama-cli --hf-repo acme/Tiny --hf-file Tiny-Q8_0.gguf -c 2048": {
        "hub": "acme/Tiny",
        "file": "Tiny-Q8_0.gguf",
    },
    "hf download acme/Tiny-GGUF Tiny-Q8_0.gguf": {"hub": TINY, "file": "Tiny-Q8_0.gguf"},
    'hf download acme/Tiny --include "*Q4_K_M*.gguf"': {"hub": "acme/Tiny", "file": ""},
    "lms get acme/Tiny-GGUF": {"hub": TINY, "file": ""},
    "acme/Tiny-GGUF": {"hub": TINY, "file": ""},
    # Addresses there that aren't a model's.
    "https://huggingface.co": {"words": ""},
    "https://huggingface.co/unsloth": {"words": "unsloth"},
    "https://huggingface.co/models?library=gguf&search=qwen3": {"words": "qwen3"},
    "https://huggingface.co/datasets/acme/chats": {"words": ""},
    # Ollama's library.
    "ollama run qwen3:8b": {"name": "qwen3:8b"},
    "  C:\\Users\\me> ollama.exe  run  qwen3:8b --verbose": {"name": "qwen3:8b"},
    "C:\\Users\\me>ollama run qwen3:8b": {"name": "qwen3:8b"},
    "`$ ollama pull --insecure qwen3:8b`": {"name": "qwen3:8b"},
    'ollama run --keepalive 5m qwen3:8b "Why is the sky blue?"': {"name": "qwen3:8b"},
    "ollama launch claude --model qwen4:35b-a3b": {"name": "qwen4:35b-a3b"},
    "ollama launch claude": {"words": ""},
    "https://ollama.com/library/qwen3": {"name": "qwen3"},
    "https://ollama.com/library/qwen3/tags": {"name": "qwen3"},
    "https://ollama.com/library/qwen3%3A8b": {"name": "qwen3:8b"},
    "https://ollama.com/library/qwen3:8b/blobs/a3de86cd1c13": {"name": "qwen3:8b"},
    "https://registry.ollama.ai/library/qwen3:8b": {"name": "qwen3:8b"},
    "library/qwen3:8b": {"name": "qwen3:8b"},
    "ollama.com/someone/tuned-qwen:8b": {"name": "someone/tuned-qwen:8b"},
    "https://ollama.com/search?q=gemma": {"words": "gemma"},
    "https://ollama.com/search?c=vision&q=gemma%204": {"words": "gemma 4"},
    "https://ollama.com/library?sort=newest": {"words": ""},
    "https://ollama.com/download": {"words": ""},
    # Any other page. Without its scheme it could be a registry of somebody's own.
    "https://github.com/ggml-org/llama.cpp": {"words": ""},
    "registry.example.com/team/model:8b": {"name": "registry.example.com/team/model:8b"},
    # Names and words.
    "“qwen3:8b”": {"name": "qwen3:8b"},
    "someone/tuned-qwen:8b": {"name": "someone/tuned-qwen:8b"},
    "../../etc": {"name": "../../etc"},
    "magnitude:hf:acme/Tiny-GGUF/Tiny-Q8_0.gguf": {
        "name": "magnitude:hf:acme/Tiny-GGUF/Tiny-Q8_0.gguf"
    },
    "gpt oss": {"words": "gpt oss"},
    # Typed on a Chinese keyboard, and with the dashes and gaps that web pages and phones make.
    "ｑｗｅｎ３：８ｂ": {"name": "qwen3:8b"},
    "qwen3.5\u201135b\u200b": {"name": "qwen3.5-35b"},
    "": {"words": ""},
}


@pytest.mark.parametrize("text", PASTED)
def test_what_a_pasted_text_names(text):
    assert model_hub.read_pasted(text) == PASTED[text]


@pytest.mark.parametrize(
    "pasted, name",
    [
        (
            f"https://huggingface.co/acme/Tiny-GGUF/blob/main/{FOLDER}",
            "Tiny-UD-Q8_0-00001-of-00002.gguf",
        ),
        ("hf download acme/Tiny-GGUF Tiny-Q8_0.gguf", "Tiny-Q8_0.gguf"),
        ("https://huggingface.co/acme/Tiny-GGUF:Q4_K_M", "Q4_K_M"),
        # Ollama takes no tag of more than 80 characters. Hugging Face goes by the end of it.
        (
            f"hf.co/acme/Tiny-GGUF/blob/main/Tiny-{'Heretic-Uncensored-' * 5}NEO-Q4_K_M.gguf",
            f"Uncensored-{'Heretic-Uncensored-' * 3}NEO-Q4_K_M",
        ),
    ],
)
def test_a_pasted_file_is_the_tag_to_download_it_by(pasted, name):
    assert model_hub.clean_model_name(pasted) == f"hf.co/acme/Tiny-GGUF:{name}"


@pytest.mark.parametrize(
    "text, name",
    [
        # What no model is called: these were sent to Ollama, which looked for a model "unsloth".
        ("https://huggingface.co/unsloth", ""),
        ("https://huggingface.co/models?search=qwen3", ""),
        ("https://hf.co/datasets/acme/chats", ""),
        ("https://ollama.com/search?q=gemma", ""),
        ("https://ollama.com/download", ""),
        # Words are looked for among the installed models (`model_choice.find`).
        ("gpt oss", "gpt oss"),
        ("“qwen4 uncensored”", "qwen4 uncensored"),
        # Ollama keeps a model under the host it was pulled from.
        ("huggingface.co/acme/Tiny-GGUF:Q4_K_M", "huggingface.co/acme/Tiny-GGUF:Q4_K_M"),
    ],
)
def test_only_a_name_is_taken_for_a_model(text, name):
    assert model_hub.clean_model_name(text) == name


def test_library_search_matches_name_and_description():
    names = [m["name"] for m in model_hub.search_library("embedding")]
    assert "nomic-embed-text" in names
    assert all(
        m["url"].startswith("https://ollama.com/library/") for m in model_hub.search_library("")
    )


@pytest.mark.parametrize(
    "typed, first",
    [
        # As people remember a name. Each of these found nothing, or only a description.
        ("gpt oss", "gpt-oss"),
        ("GPT-OSS 20B", "gpt-oss"),
        ("deepseek r1", "deepseek-r1"),
        ("Deep Seek R1", "deepseek-r1"),
        ("r1", "deepseek-r1"),
        ("mistral nemo", "mistral-nemo"),
        ("phi 4", "phi4"),
        ("phi-4", "phi4"),
        ("llama 3.1", "llama3.1"),
        ("llama 3.1 8b", "llama3.1"),
        ("Llama-3.1-8B-Instruct", "llama3.1"),
        ("qwen 2.5 coder", "qwen2.5-coder"),
        ("glm 4.7", "glm-4.7-flash"),
        ("qwen 3 vl 8b", "qwen3-vl"),
        ("chat gpt", "gpt-oss"),
        # The name that was typed, before longer ones that begin with it.
        ("qwen 3", "qwen3"),
        ("qwen3", "qwen3"),
        ("qwen 4", "qwen4"),
        ("Gemma 4", "gemma4"),
        ("mistral", "mistral"),
        # With a size, first the families that come in it.
        ("llama 3b", "llama3.2"),
        ("qwen 9b", "qwen3.5"),
        ("671b", "deepseek-r1"),
        # What people paste.
        ("ollama run qwen3:8b", "qwen3"),
        ("https://ollama.com/library/qwen3", "qwen3"),
        ("https://ollama.com/library/llama3.1:8b-instruct-q4_K_M", "llama3.1"),
        ("https://ollama.com/search?q=gpt%20oss", "gpt-oss"),
        ("https://huggingface.co/unsloth/gemma-4-12B-it-GGUF", "gemma4"),
        # A slip of the finger, or a version that isn't there.
        ("lama 3.2", "llama3.2"),
        ("deepsek r1", "deepseek-r1"),
        ("qwem3", "qwen3"),
        ("gemma 2", "gemma4"),
        # What it is for, around the name. "for" stands in some descriptions and not in others.
        ("qwen3 8b for coding", "qwen3"),
        ("llama 3.1 8b for writing", "llama3.1"),
        ("the best model for coding", "qwen3-coder"),
        ("qwem3 for coding", "qwen3"),
    ],
)
def test_the_library_is_searched_the_way_people_remember_a_name(typed, first):
    assert [m["name"] for m in model_hub.search_library(typed)][:1] == [first]


@pytest.mark.parametrize(
    "typed, asked",
    [
        ("gpt-oss 120b", "120b"),
        ("gemma 27b", "27b"),
        ("ollama run llama3.1:8b", "8b"),
        ("qwen4 35b", "35b-a3b"),
        ("gpt-oss", ""),
        ("gpt-oss 7b", ""),
    ],
)
def test_a_library_search_says_which_size_was_asked_for(typed, asked):
    # The page answered "gpt-oss 120b" with "20B runs well".
    assert model_hub.search_library(typed)[0]["asked"] == asked


@pytest.mark.parametrize(
    "typed, listed",
    [
        ("mistral small", False),  # answered with Ministral 3 and Devstral Small 2
        ("mistral-small3.2:24b", False),
        ("llama 4", False),
        ("qwen4 8b", False),
        ("mistral", True),
        ("gemma 27b", True),
        ("gpt-oss:20b", True),
        # These were taken for slips of the finger: SmolLM2, which can't see, came without a word.
        ("smolvlm2", False),
        ("gemma3n", False),
        ("gemma 3n", False),
        ("mixtral", False),
        ("magistral", False),
        ("qwem3", True),  # a slip of the finger
        # What a model can do is no name that could be missing, nor are the words around it.
        ("qwen3 8b for coding", True),
        ("llama 3.1 8b for writing", True),
        ("qwen4 8b for coding", False),
        ("mistral small for coding", False),
        ("the best model for coding", True),
        ("coding", True),
        ("qwen vision", True),
        ("", True),
    ],
)
def test_a_library_search_says_when_the_model_that_was_named_is_not_listed(typed, listed):
    assert {row["only_close"] for row in model_hub.search_library(typed)} == {not listed}


@pytest.mark.parametrize(
    "typed, slip", [("qwem3", True), ("deapseek", True), ("qwen3", False), ("smolvlm2", False)]
)
def test_a_library_search_says_when_it_took_the_text_for_a_slip(typed, slip):
    assert {row["slip"] for row in model_hub.search_library(typed)} == {slip}


def test_a_library_search_puts_names_before_descriptions():
    def names(typed):
        return [m["name"] for m in model_hub.search_library(typed)]

    # "Mistral" is in the description of four more, and the first three were not called that.
    found = names("mistral")
    assert found[:3] == ["mistral", "mistral-5-nano", "mistral-nemo"]
    assert {"ministral-3", "devstral-small-2"} <= set(found[3:])
    assert names("google")[0] == "gemma4"
    assert "llama3.2" in names("meta")
    # One word, however it ends.
    assert set(names("code")) == set(names("coding")) == set(names("coder"))
    assert names("coder")[:2] == ["qwen3-coder", "qwen2.5-coder"]
    assert "qwen3-vl" in names("qwen vision")
    assert names("a model nobody ever made") == names("пример") == []


def test_the_library_says_how_big_every_download_is():
    # Nobody could tell what "qwen3:32b · Download" would cost them: the size was nowhere.
    families = {m["name"]: m for m in model_hub.search_library("")}
    for family in families.values():
        # A family that comes in one size has no size in its name, and "" stands for it.
        assert list(family["about"]) == (family["sizes"] or [""])
        assert list(family["about"]) == list(family["fits"]) == list(family["fit_notes"])
        sizes = list(family["about"].values())
        assert all(isinstance(n, int) and 100e6 < n < 1e12 for n in sizes)
    # What ollama.com shows for them. All of these were a guess of 0.65 bytes for a parameter,
    # which made 7.2 GB of Gemma "about 1.3 GB".
    assert families["qwen3"]["about"]["32b"] == 20_000_000_000
    assert families["gemma4"]["about"]["e2b"] == 7_200_000_000
    assert families["glm-ocr"]["about"] == {"": 2_200_000_000}


def test_the_library_knows_the_models_of_today():
    # Qwen 4 is what the owner of this app runs, and it wasn't in the list (Dec 2026).
    have = {f"{m['name']}:{s}" for m in model_hub.search_library("") for s in m["about"]}
    assert {"qwen4:35b-a3b", "muse-glimmer-1.5:30b", "inkling-2-mini:26b-a5b"} <= have
    assert {"qwen3.8:27b", "ornith-1.5:9b", "mistral-5-nano:95b-a7b", "lfm2.5:8b"} <= have


def test_what_is_too_big_for_this_computer_comes_last_in_the_library() -> None:
    """On a laptop the list began with four red "Too big" rows, and seven of the first ten were."""
    laptop = hardware.Hardware(ram=16 * 1024**3)
    rows = model_hub.search_library("", laptop)
    too_big = [set(row["fits"].values()) == {"no"} for row in rows]
    assert too_big == sorted(too_big) and not too_big[0] and too_big[-1]
    # Whoever types a name gets that one first, whether it fits or not.
    assert model_hub.search_library("qwen3-coder", laptop)[0]["name"] == "qwen3-coder"
    # And where everything fits, it is the order of the list.
    here = [row["name"] for row in model_hub.search_library("", hardware.Hardware(ram=2**43))]
    assert here == [entry["name"] for entry in model_hub.OLLAMA_LIBRARY if entry["name"] in here]


def test_a_model_that_cannot_chat_is_listed_only_for_who_asks():
    everything = [m["name"] for m in model_hub.search_library("")]
    assert not any("embed" in name for name in everything) and "bge-m3" not in everything
    for asked in ("nomic-embed-text", "bge", "embedding"):
        found = model_hub.search_library(asked)
        assert found and all(m["caps"] == ["embedding"] for m in found)


# ------------------------------------------------------------- downloads --


class _FakeClient:
    def __init__(self, events, gate: threading.Event | None = None):
        self.events = events
        self.gate = gate
        self.asked = threading.Event()
        self.closed = False

    def pull_stream(self, model):
        try:
            self.asked.set()
            for i, event in enumerate(self.events):
                if self.gate is not None and i == 1:
                    self.gate.wait(5)
                yield event
        finally:
            self.closed = True


def _until(check, timeout=5.0):
    deadline = time.time() + timeout
    while not check() and time.time() < deadline:
        time.sleep(0.005)
    assert check()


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


def test_the_bar_knows_the_whole_size_from_the_start():
    # Ollama names a file only when it comes to it: "100% of 167 MB", then "63% of 266 MB".
    here, big, small = ("sha256:" + c * 64 for c in "abc")
    gate = threading.Event()

    class _Client(_FakeClient):
        def list_models_detailed(self):
            return []

        def has_blob(self, digest):
            return digest == here

    bytes_come = {"status": "pulling b", "digest": big, "total": 160, "completed": 160}
    client = _Client([{"status": "pulling manifest"}, bytes_come], gate)
    plan = pull_repair.Plan("https://registry/v2/a", {here: 30, big: 160, small: 10})
    manager = model_hub.PullManager(lambda: client, plan=lambda _name: plan, retry_delays=())
    manager.start("qwen3:8b")
    deadline = time.time() + 5
    while manager.list()[0]["total"] != 200 and time.time() < deadline:
        time.sleep(0.01)
    entry = manager.list()[0]
    assert (entry["completed"], entry["total"]) == (30, 200)
    gate.set()
    _until(lambda: manager.list()[0]["completed"] == 190)
    assert manager.list()[0]["total"] == 200
    manager.cancel("qwen3:8b")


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
    deadline = time.time() + 5
    while not client.closed and time.time() < deadline:
        time.sleep(0.01)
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


@pytest.mark.parametrize(
    "first, second, called",
    [
        ("qwen3", "Qwen3:latest", "qwen3"),
        ("Qwen3:8B", "library/qwen3:8b", "qwen3:8b"),
        ("registry.ollama.ai/library/phi4", "phi4", "phi4"),
        ("huggingface.co/a/B-GGUF:Q4_K_M", "hf.co/a/b-gguf:q4_k_m", "hf.co/a/B-GGUF:Q4_K_M"),
        (
            "llama3.1:8b-instruct-q4_K_M",
            "llama3.1:8b-instruct-q4_K_M",
            "llama3.1:8b-instruct-q4_K_M",
        ),
    ],
)
def test_two_spellings_of_one_model_are_one_download(first, second, called):
    gate = threading.Event()
    asked = []

    class _Client(_FakeClient):
        def pull_stream(self, model):
            asked.append(model)
            yield from super().pull_stream(model)

    manager = model_hub.PullManager(lambda: _Client([_some(1), {"status": "success"}], gate))
    manager.start(first)
    manager.start(second)
    _until(lambda: asked)
    assert [row["model"] for row in manager.list()] == [called] == asked
    assert manager.cancel(second)  # and it can be stopped under either
    manager.dismiss(second)
    assert manager.list() == []
    gate.set()


def test_running_downloads_come_first_then_failed_then_ready_newest_on_top():
    gate = threading.Event()
    scripts = {
        "ready1": [{"status": "success"}],
        "failed": [{"error": "pull model manifest: file does not exist"}],
        "ready2": [{"status": "success"}],
        "going1": [_some(1), {"status": "success"}],
        "going2": [_some(1), {"status": "success"}],
    }

    class _Client:
        def pull_stream(self, model):
            yield from _FakeClient(scripts[model], gate).pull_stream(model)

    manager = model_hub.PullManager(_Client)
    for name in scripts:
        manager.start(name)
        time.sleep(0.01)
    _until(lambda: sum(row["state"] == "running" for row in manager.list()) == 2)
    order = [row["model"] for row in manager.list()]
    assert order == ["going2", "going1", "failed", "ready2", "ready1"]
    gate.set()


def test_a_download_of_an_installed_model_is_answered_at_once():
    # Nothing to fetch, but it was loaded once more to see that it runs, and offline it waited for
    # an internet it didn't need.
    files = {"sha256:" + c * 64: 50 for c in "ab"}
    here = set(files)
    checked = []

    class _Client(_FakeClient):
        def list_models_detailed(self):
            return [{"name": "phi4:latest"}]

        def has_blob(self, digest):
            return digest in here

    def run(plan, *events):
        client = _Client(list(events))
        manager = model_hub.PullManager(
            lambda: client,
            plan=lambda _name: plan,
            load_check=lambda name, _stop: checked.append(name),
        )
        manager.start("phi4")
        return _wait(manager, "phi4", "done")["status"], client.closed

    plan = pull_repair.Plan("https://registry/v2/a", files)
    # Ollama is asked all the same, for the name may stand for something newer that is here too.
    assert run(plan, _some(100), {"status": "success"}) == ("Already on this computer", True)
    assert run(plan, {"error": "dial tcp: no such host"}) == ("Already on this computer", True)
    assert run(None) == ("Already on this computer", False)  # no internet
    assert not checked
    here.pop()
    assert run(plan, _some(100), {"status": "success"}) == ("Ready to use", True)  # an update
    assert checked == ["phi4"]


def test_ready_to_use_goes_when_the_model_is_deleted_elsewhere(monkeypatch):
    monkeypatch.setattr(model_hub.PullManager, "LOOK_EVERY", 0.0)
    here = []

    class _Client(_FakeClient):
        def list_models_detailed(self):
            return [{"name": f"{n}:latest"} for n in here]

    manager = model_hub.PullManager(lambda: _Client([{"status": "success"}]))
    here += ["phi4", "qwen3"]
    manager.start("phi4")
    manager.start("qwen3")
    _until(lambda: [r["state"] for r in manager.list()] == ["done", "done"])
    for row in manager._pulls.values():
        row["finished"] -= 60
    time.sleep(0.05)
    assert len(manager.list()) == 2
    here.remove("phi4")  # in a terminal
    _until(lambda: [r["model"] for r in manager.list()] == ["qwen3"])


@pytest.mark.parametrize("name", ["", "../x", "a b", "-rf", "x;rm"])
def test_invalid_model_names_are_refused(name):
    manager = model_hub.PullManager(lambda: _FakeClient([]))
    with pytest.raises(ValueError):
        manager.start(name)


# ----------------------------------------------- how fast, how long, and is it moving --
# "12 MB/s" for the first second of a continued download on a 1 MB/s line, "1 MB/s" whatever
# the speed after a retry, and "Downloading…" for ever while nothing came in (Dec 2026).

MB = 1_000_000


class _Line:
    """A download seen by a meter, on a clock the test moves."""

    def __init__(self, here=0, total=100 * MB):
        self.now, self.completed, self.total = 1000.0, here, total
        self.meter = pull_progress.Meter(clock=lambda: self.now)
        self.meter.count(here)

    def run(self, seconds, speed, step=0.25):
        """Every quarter of a second a little more arrives; returns the figures at the end."""
        for _ in range(round(seconds / step)):
            self.now += step
            if speed:
                self.completed += round(speed * step)
                self.meter.count(self.completed)
        return self.look()

    def look(self):
        return self.meter.figures(self.completed, self.total)


def test_the_speed_is_what_came_in_lately_not_what_was_here_already():
    line = _Line(here=60 * MB)
    assert line.look() == {"rate": None, "eta": None, "stalled": 0}
    assert line.run(2, 1 * MB)["eta"] is None  # too soon: a slow first second would say hours
    figures = line.run(5, 1 * MB)
    assert figures["rate"] == pytest.approx(1 * MB, rel=0.05)
    assert figures["eta"] == pytest.approx(33, abs=1) and figures["stalled"] == 0
    # A line that gets slower is slower within seconds, and a slow one is not rounded up.
    assert line.run(10, 0.3 * MB)["rate"] == pytest.approx(0.3 * MB, rel=0.05)


def test_the_time_left_does_not_jump_with_every_gust():
    line = _Line(total=2_000 * MB)
    line.run(60, 10 * MB)
    before = line.look()["eta"]
    after = line.run(3, 2 * MB)["eta"]  # three slow seconds are not five times the wait
    assert before < after < before * 1.1


def test_an_hour_stays_an_hour_when_the_line_is_slow_for_half_a_minute():
    """A line that others use too: "about 50 min left" was "about 1 h 20 min" a moment later, and
    back again."""
    line = _Line(total=36_000 * MB)
    line.run(400, 11 * MB)
    before = line.look()["eta"]
    after = line.run(30, 2.5 * MB)["eta"]
    assert before < after < before * 1.15
    assert line.look()["rate"] == pytest.approx(2.5 * MB, rel=0.05)  # that is what comes in now
    # One that lasts is believed within minutes, and near the end the last minute counts alone.
    slow = line.run(300, 2.5 * MB)["eta"]
    assert slow == pytest.approx((line.total - line.completed) / (2.5 * MB), rel=0.05)
    line.completed = line.total - 1_000 * MB
    line.meter.count(line.completed)
    line.run(61, 5 * MB)
    left = (line.total - line.completed) / (5 * MB)
    assert line.look()["eta"] == pytest.approx(left, rel=0.05)


def test_a_download_that_gets_nothing_grows_older_by_itself():
    line = _Line()
    line.run(20, 2 * MB)
    line.now += 2
    assert line.look()["stalled"] == 0  # a breath, not a standstill
    line.now += 13
    assert line.look() == {"rate": 0, "eta": None, "stalled": 15}


def test_after_a_break_the_speed_starts_over():
    line = _Line(total=1_000 * MB)
    line.run(20, 2 * MB)
    line.now += 3600  # the internet was gone, or the computer slept
    figures = line.run(4, 5 * MB)
    assert figures["rate"] == pytest.approx(5 * MB, rel=0.1) and figures["stalled"] == 0
    # The same when the download was begun again and tells anew what is here.
    line.meter.fresh()
    line.now += 30
    assert line.look()["rate"] is None and line.look()["stalled"] == 30
    line.meter.count(0)
    line.completed = 0
    # It has begun, so what went before is no standstill: twenty seconds without Ollama, and the
    # first moments of the download said "waiting for the connection".
    assert line.look()["stalled"] == 0
    assert line.run(4, 1 * MB)["rate"] == pytest.approx(1 * MB, rel=0.1)


def test_a_piece_that_is_thrown_away_changes_the_time_left_and_not_the_speed():
    line = _Line()
    before = line.run(10, 2 * MB)
    line.completed -= 15 * MB  # Ollama fetches a piece again whose connection was reset
    line.meter.count(line.completed)
    after = line.look()
    assert after["rate"] == before["rate"] and after["stalled"] == 0
    assert after["eta"] == pytest.approx(before["eta"] + 7.5, abs=1)
    assert line.run(4, 2 * MB)["rate"] == pytest.approx(2 * MB, rel=0.05)


def test_no_time_left_is_told_when_the_end_is_not_known():
    line = _Line(total=0)
    assert line.run(10, 1 * MB)["eta"] is None
    line = _Line(here=90 * MB)
    line.run(10, 1 * MB)
    assert line.look()["eta"] is None  # everything is here


# ----------------------------------------------- downloads that go wrong --
# Mete hit errors "for a plethora of reasons" (Dec 2026). What passes on its own
# is retried; what can't fails at once with a sentence saying what to do.


class _Script:
    """A client factory whose every connection plays the next script: a list of
    events, or an exception raised before any event."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.connections = 0

    def __call__(self):
        self.connections += 1
        script = self.scripts.pop(0) if self.scripts else [{"status": "success"}]

        class _C:
            def pull_stream(self, model):
                if isinstance(script, Exception):
                    raise script
                for event in script:
                    if isinstance(event, Exception):
                        raise event
                    yield event

        return _C()


def _manager(script, **kw):
    return model_hub.PullManager(script, retry_delays=(0, 0, 0), **kw)


def test_a_dropped_connection_is_retried_and_keeps_its_progress():
    script = _Script(
        [
            {"status": "pulling a", "digest": "a", "total": 100, "completed": 40},
            {
                "error": "max retries exceeded: read tcp: wsarecv: An existing connection was forcibly closed by the remote host."
            },
        ],
        [
            {"status": "pulling a", "digest": "a", "total": 100, "completed": 100},
            {"status": "success"},
        ],
    )
    manager = _manager(script)
    manager.start("qwen3:8b")
    entry = _wait(manager, "qwen3:8b", "done")
    assert script.connections == 2
    assert (entry["completed"], entry["total"]) == (100, 100)


def test_a_permanent_error_is_not_retried():
    script = _Script(
        [
            {
                "error": "pull model manifest: 412: The model you are attempting to pull requires a newer version of Ollama."
            }
        ]
    )
    manager = _manager(script)
    manager.start("gemma9:4b")
    entry = _wait(manager, "gemma9:4b", "error")
    assert script.connections == 1
    assert "newer Ollama" in entry["error"]
    assert "412" in entry["detail"]  # Ollama's own words stay available


ODD = {"error": "flux capacitor: 0x88 desynchronised"}  # words nobody has met


def _some(completed, total=100):
    return {"status": "pulling a", "digest": "a", "total": total, "completed": completed}


def test_an_odd_error_is_given_up_on_while_there_is_nothing_to_lose():
    script = _Script(*[[ODD]] * 10)
    manager = _manager(script)
    manager.start("phi4")
    entry = _wait(manager, "phi4", "error")
    assert script.connections == 4  # the first try and three more
    assert "doesn't know" in entry["error"] and "flux" in entry["detail"]
    assert entry["can_retry"]


@pytest.mark.parametrize(
    "error, completed",
    [
        # Given up on after a minute offline, which deleted what a whole night had brought in.
        ("max retries exceeded: unexpected EOF", 0),
        ("dial tcp: lookup registry.ollama.ai: no such host", 0),
        ("pull model manifest: 503: Service Unavailable", 0),
        ("429 Too Many Requests", 0),
        ("pull model manifest: invalid character '<' looking for beginning of value", 0),
        # At the start these are for the person to settle. Half a model later it is a hotel's
        # sign-in page, a VPN, or words nobody has met: no reason to delete that half.
        ("tls: failed to verify certificate: x509: certificate signed by unknown authority", 40),
        ("pull model manifest: 403: Forbidden", 40),
        (ODD["error"], 40),
    ],
)
def test_what_passes_is_waited_out_however_long_it_takes(error, completed):
    fails = [[*([_some(completed)] if completed else []), {"error": error}]] * 25
    script = _Script(*fails, [_some(100), {"status": "success"}])
    manager = _manager(script)
    manager.start("phi4")
    assert _wait(manager, "phi4", "done")["detail"] == ""
    assert script.connections == 26


def test_a_file_that_keeps_arriving_damaged_is_not_fetched_for_ever():
    # Every try moves the bar, so nothing that only counts standstills would ever end it.
    damaged = [_some(0), _some(100), {"error": "digest mismatch, file must be downloaded again"}]
    script = _Script(*[damaged] * 10)
    manager = _manager(script)
    manager.start("phi4")
    assert "damaged" in _wait(manager, "phi4", "error")["error"]
    assert script.connections == 3


def test_a_waiting_download_says_what_for_and_goes_on_at_once_when_asked():
    lost = {"error": "max retries exceeded: unexpected EOF"}
    script = _Script([_some(40), lost], [_some(40), lost], [_some(90), {"status": "success"}])
    manager = model_hub.PullManager(script, retry_delays=(60.0,))
    manager.start("phi4")
    _until(lambda: manager.list()[0]["waiting"])
    row = manager.list()[0]
    assert row["state"] == "running" and row["rate"] is None and row["eta"] is None
    assert row["status"] == ("The connection to the download server dropped. Trying again in 60s…")
    assert (row["completed"], row["total"]) == (40, 100)
    # "Try now": the row went on counting down until somebody looked again, so the press did nothing.
    said = manager.start("phi4")["status"]
    assert said == "The connection to the download server dropped. Trying again…"
    _until(lambda: script.connections == 2 and "is kept" in manager.list()[0]["status"])
    assert "goes on as soon as it can" in manager.list()[0]["status"]  # no more counting down
    manager.start("phi4")
    _wait(manager, "phi4", "done")


def test_a_countdown_starts_at_its_first_second(monkeypatch):
    # Between two looks Windows' clock often stands still, and 60 seconds put on it and taken off
    # again can come out as 60.00000000001: "Trying again in 61s…" for a wait of 60.
    frozen = SimpleNamespace(monotonic=lambda: 131023.999, time=time.time, sleep=time.sleep)
    monkeypatch.setattr(model_hub, "time", frozen)
    script = _Script([{"error": "dial tcp: lookup registry.ollama.ai: no such host"}])
    manager = model_hub.PullManager(script, retry_delays=(60.0,))
    manager.start("phi4")
    _until(lambda: manager.list()[0]["waiting"])
    assert manager.list()[0]["status"].endswith("Trying again in 60s…")
    worker = manager._runs["phi4"].thread
    manager.cancel("phi4")
    worker.join(5)


def test_cancel_ends_a_wait_at_once():
    script = _Script([{"error": "dial tcp: lookup registry.ollama.ai: no such host"}])
    manager = model_hub.PullManager(script, retry_delays=(600.0,))
    manager.start("phi4")
    _until(lambda: manager.list()[0]["waiting"])
    worker = manager._runs["phi4"].thread
    manager.cancel("phi4")
    worker.join(5)
    assert not worker.is_alive() and manager.list()[0]["state"] == "cancelled"
    assert script.connections == 1


def test_a_download_without_data_says_so(monkeypatch):
    # "Downloading… · 4.8 MB of 18.2 MB" for as long as anyone looked, with nothing coming in.
    gate = threading.Event()
    monkeypatch.setattr(pull_progress, "_BREATH", 0.0)
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        model_hub.pull_progress, "Meter", lambda real=pull_progress.Meter: real(lambda: clock.now)
    )
    client = _FakeClient([_some(40), {"status": "success"}], gate)
    manager = model_hub.PullManager(lambda: client)
    manager.start("phi4")
    _until(lambda: manager.list()[0]["completed"] == 40)
    assert manager.list()[0]["status"] == "Downloading…" and not manager.list()[0]["waiting"]
    clock.now += 20
    row = manager.list()[0]
    assert row["stalled"] == 20 and row["waiting"]
    assert row["status"] == "No data is coming in. Still trying…"
    clock.now += 3600
    assert "Check your internet connection" in manager.list()[0]["status"]
    gate.set()
    assert _wait(manager, "phi4", "done")["stalled"] == 0


def test_what_came_before_the_download_is_no_silence_of_its_server(monkeypatch):
    # "The download server isn't answering. Still trying…" and "Try now", right after Cagentic had
    # waited half a minute for a busy Ollama. Nobody had asked that server anything yet.
    gate, clock = threading.Event(), SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        model_hub.pull_progress, "Meter", lambda real=pull_progress.Meter: real(lambda: clock.now)
    )

    def check(_name):
        clock.now += 25
        return ""

    client = _FakeClient([{"status": "pulling manifest"}, _some(40), {"status": "success"}], gate)
    manager = model_hub.PullManager(lambda: client, check=check)
    manager.start("phi4")
    _until(lambda: "Checking" not in manager.list()[0]["status"] and clock.now > 1000)
    row = manager.list()[0]
    assert (row["status"], row["waiting"]) == ("Looking up its files…", False)
    clock.now += 20
    assert "isn't answering" in manager.list()[0]["status"]  # now it is its own
    gate.set()
    _wait(manager, "phi4", "done")


def test_the_last_byte_is_a_hundred_percent_and_what_follows_has_a_name():
    # "99%" and "100 MB of 101 MB" for the half minute that Ollama checked the files.
    gate = threading.Event()
    checking = {"status": "verifying sha256 digest"}
    client = _FakeClient([_some(99), checking, {"status": "success"}])
    client.gate = None
    manager = model_hub.PullManager(
        lambda: client, load_check=lambda _name, _cancel: gate.wait(5) and None
    )
    real, seen = manager._update, []

    def update(run, **changes):
        real(run, **changes)
        seen.append(manager.list()[0])

    manager._update = update
    manager.start("phi4")
    _until(lambda: "Making sure" in manager.list()[0]["status"])
    gate.set()
    _wait(manager, "phi4", "done")
    after = [r for r in seen if r["status"].startswith("Downloaded")]
    assert {r["status"] for r in after} == {
        "Downloaded. Checking the files…",
        "Downloaded. Making sure it runs…",
    }
    assert {(r["completed"], r["total"], r["stalled"]) for r in after} == {(100, 100, 0)}
    # It is installed before it is tried out, so nobody has to wait for that to choose it.
    assert [r["usable"] for r in after] == ["runs" in r["status"] for r in after]
    assert manager.list()[0]["usable"]


def test_a_stream_that_ends_without_success_is_not_called_ready():
    script = _Script(
        [{"status": "pulling a", "digest": "a", "total": 9, "completed": 3}],
        [{"status": "success"}],
    )
    manager = _manager(script)
    manager.start("llama3.2")
    _wait(manager, "llama3.2", "done")
    assert script.connections == 2


def test_an_ollama_that_stopped_is_started_again():
    from cagentic.ollama_client import OllamaUnreachableError

    started = []
    script = _Script(OllamaUnreachableError("nothing is listening at http://127.0.0.1:11434"))
    manager = _manager(script, ensure_ollama=lambda: started.append(1) or "")
    manager.start("llama3.2")
    _wait(manager, "llama3.2", "done")
    assert started == [1]


def _no_ollama(monkeypatch, **hooks):
    """A manager on a computer where nothing answers until `there` is set."""
    from cagentic.ollama_client import OllamaUnreachableError

    monkeypatch.setattr(model_hub.PullManager, "SOON", 0.02)
    there = threading.Event()

    def client():
        if not there.is_set():
            raise OllamaUnreachableError("nothing is listening at http://127.0.0.1:11434")
        return _FakeClient([{"status": "success"}])

    return model_hub.PullManager(client, retry_delays=(60.0,) * 4, **hooks), there


def test_a_computer_without_ollama_is_told_what_is_missing(monkeypatch):
    # "Ollama isn't running. If it doesn't start by itself, open it.", and that for ever, to somebody
    # who has no Ollama to open.
    monkeypatch.setattr(model_hub.PullManager, "SETS_UP", 0.3)
    started, missing = [], ["Ollama isn't installed on this computer."]
    seen_missing = [0.0]

    def look():
        if missing[0]:
            seen_missing[0] = time.monotonic()
        return missing[0]

    manager, there = _no_ollama(
        monkeypatch,
        ensure_ollama=lambda: started.append(time.monotonic()) or "Ollama was started, but it …",
        cannot_start=look,
    )
    row = manager.start("llama3.2")
    assert row["ollama"] == ""  # nobody has looked yet
    _until(lambda: manager.list()[0]["ollama"] == "stopped")
    row = manager.list()[0]
    assert row["waiting"] and row["problem"] == missing[0]
    said = "Ollama isn't installed on this computer. The download starts by itself once it is."
    assert row["status"] == said  # and no counting down to a try that can't help

    # Installed now. Its own setup starts it when it is done, and started into the middle of that it
    # would come up without half of its files.
    missing[0] = ""
    _until(lambda: manager.list()[0]["problem"] == "")
    assert manager.list()[0]["status"].startswith("Ollama isn't running. If it doesn't start by")
    _until(lambda: started)
    assert started[0] - seen_missing[0] >= 0.3
    there.set()
    assert _wait(manager, "llama3.2", "done")["ollama"] == ""
    assert len(started) == 1


def test_why_ollama_did_not_start_is_in_the_row_of_the_download(monkeypatch):
    why = "Ollama was started but stopped again. Open it yourself to see what it says."
    manager, _ = _no_ollama(monkeypatch, ensure_ollama=lambda: why, cannot_start=lambda: "")
    manager.start("llama3.2")
    _until(lambda: why in manager.list()[0]["status"])
    assert manager.list()[0]["status"] == f"{why} The download starts as soon as it can."
    manager.cancel("llama3.2")
    # On another computer it can't be started from here, and it is no use telling people to "try
    # again" when the download does that by itself.
    away = "Ollama can't be reached at http://nas:11434. Check that it is running there, then try again."
    manager, _ = _no_ollama(monkeypatch, ensure_ollama=lambda: why, cannot_start=lambda: away)
    manager.start("llama3.2")
    _until(lambda: manager.list()[0]["problem"] == away)
    assert manager.list()[0]["status"] == (
        "Ollama can't be reached at http://nas:11434. Check that it is running there. "
        "The download starts as soon as it can."
    )
    manager.cancel("llama3.2")


def test_the_downloader_of_the_app_knows_whether_ollama_is_installed(monkeypatch):
    from cagentic import desktop

    client = SimpleNamespace(host="http://127.0.0.1:11434")
    monkeypatch.setattr(desktop, "_is_a_service", lambda host: False)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    monkeypatch.setattr("cagentic.ollama_client._FACTS", {})
    downloads = model_hub.ollama_downloads(lambda: client)
    assert downloads._cannot_start() == "Ollama isn't installed on this computer."
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: ["ollama", "serve"])
    assert downloads._cannot_start() == ""


def test_an_ollama_that_goes_away_mid_download_gets_the_time_to_come_back_by_itself(monkeypatch):
    # It restarts for its own update, and the old one started into that is in the update's way.
    # That took it longer than the seven seconds it got at first.
    from cagentic.ollama_client import OllamaUnreachableError

    gone = OllamaUnreachableError("nothing is listening at http://127.0.0.1:11434")
    monkeypatch.setattr(model_hub.PullManager, "_was_installed", lambda *_a: False)
    monkeypatch.setattr(model_hub.PullManager, "COMES_BACK", 0.3)
    monkeypatch.setattr(model_hub.PullManager, "SOON", 0.02)
    started = []
    script = _Script([_some(40), gone], *[gone] * 200)
    began = time.monotonic()
    manager = model_hub.PullManager(
        script,
        retry_delays=(60.0,),
        ensure_ollama=lambda: started.append(time.monotonic()) or "Ollama couldn't be started.",
    )
    manager.start("llama3.2")
    _until(lambda: started)
    assert started[0] - began >= 0.3
    _until(lambda: script.connections > 40)
    assert len(started) == 1  # not again and again: somebody may have closed it on purpose
    manager.cancel("llama3.2")


def test_an_ollama_that_is_back_is_noticed_at_once(monkeypatch):
    # "Ollama isn't running. If it doesn't start by itself, open it." It was opened, and the row
    # went on saying so until the next try, up to 15 seconds later.
    from cagentic.ollama_client import OllamaUnreachableError

    monkeypatch.setattr(model_hub.PullManager, "SOON", 0.02)
    gone = OllamaUnreachableError("nothing is listening at http://127.0.0.1:11434")
    script = _Script(*[gone] * 5, [{"status": "success"}])
    manager = model_hub.PullManager(script, retry_delays=(60.0,))
    manager.start("llama3.2")
    _wait(manager, "llama3.2", "done")


def test_cancel_is_immediate_and_a_new_start_is_not_overwritten_by_the_old_worker():
    gate, gate2 = threading.Event(), threading.Event()
    first = _FakeClient([{"status": "pulling manifest"}, {"status": "success"}], gate)
    second = _FakeClient([{"status": "pulling manifest"}, {"status": "success"}], gate2)
    clients = [first, second]
    manager = model_hub.PullManager(lambda: clients.pop(0), retry_delays=())
    manager.start("qwen3:8b")
    assert first.asked.wait(5)  # a cancel before that would find nothing to close
    assert manager.cancel("qwen3:8b")
    assert manager.list()[0]["state"] == "cancelled"  # not "Cancelling…" until Ollama speaks
    manager.start("qwen3:8b")  # again, while the first worker is still blocked
    gate.set()  # the old worker wakes and winds down
    deadline = time.time() + 5
    while not first.closed and time.time() < deadline:
        time.sleep(0.01)
    assert first.closed
    assert manager.list()[0]["state"] == "running"  # the old worker's ending wasn't written
    gate2.set()
    _wait(manager, "qwen3:8b", "done")


def test_a_download_ollama_cannot_run_says_so_before_the_first_chat():
    # Mete, Dec 2026: Muse-Glimmer-1.5 downloaded, then every chat failed with
    # "unknown projector type". The download row now says so and offers Delete.
    checked = []

    def load_check(name, _cancel):
        checked.append(name)
        return "Ollama can't run this model yet: its vision part is newer than your Ollama."

    manager = model_hub.PullManager(
        lambda: _FakeClient([{"status": "success"}]), load_check=load_check
    )
    manager.start("hf.co/a/b:Q8_0")
    entry = _wait(manager, "hf.co/a/b:Q8_0", "done")
    assert checked == ["hf.co/a/b:Q8_0"]
    assert "can't run" in entry["warning"]
    assert entry["status"] == "Downloaded, but Ollama can't run it"


def test_a_model_that_loads_is_ready_with_no_warning():
    manager = model_hub.PullManager(
        lambda: _FakeClient([{"status": "success"}]), load_check=lambda name, cancel: None
    )
    manager.start("phi4")
    entry = _wait(manager, "phi4", "done")
    assert entry["warning"] == "" and entry["status"] == "Ready to use"


def test_cancel_during_the_check_skips_the_check_because_the_model_is_there():
    # It used to say "Cancelled" about a model that was installed and stayed.
    checking, stopped, refreshed = threading.Event(), threading.Event(), threading.Event()

    def load_check(_name, cancel):
        checking.set()
        if cancel.wait(5):
            stopped.set()
        return "Ollama can't run this model yet."

    manager = model_hub.PullManager(
        lambda: _FakeClient([{"status": "success"}]),
        load_check=load_check,
        on_change=refreshed.set,
    )
    manager.start("phi4")
    assert checking.wait(5)
    assert refreshed.is_set()  # installed is installed: the model list doesn't wait for the check
    assert manager.cancel("phi4")
    entry = manager.list()[0]
    assert (entry["state"], entry["status"], entry["usable"]) == ("done", "Ready to use", True)
    assert stopped.wait(5)  # and Ollama doesn't go on loading it for nobody
    assert manager.list()[0]["warning"] == ""


def _check(monkeypatch, *answers):
    """What the check after a download says, and what it asked Ollama, for these answers."""
    asked, left = [], list(answers)

    class _Call:
        def post(self, _url, json=None, timeout=None):
            asked.append(json)
            status, text = left.pop(0)
            return _Resp(status=status, text=text)

        def hang_up(self):
            pass

    monkeypatch.setattr("cagentic.ollama_client.Call", _Call)
    client = OllamaClient(keep_alive="30m", num_ctx=32768, load_options={"num_gpu": 99})
    return client.load_check("m"), asked


def test_load_check_really_loads_the_model_but_lightly(monkeypatch):
    # An empty prompt with keep_alive 0 tells Ollama to unload: 200 in 29 ms, nothing checked.
    # A chat's own options took ten times the memory, and Ollama unloaded another model for it.
    said, asked = _check(monkeypatch, (200, ""))
    assert said == "" and len(asked) == 1
    assert asked[0]["prompt"] == "" and asked[0]["keep_alive"] == "1s"
    assert asked[0]["options"]["num_gpu"] == 0 and asked[0]["options"]["num_ctx"] <= 2048


def test_load_check_reports_only_load_failures(monkeypatch):
    body = (
        '{"error":"llama-server process has terminated: exit status 1: unknown projector type: x"}'
    )
    said, asked = _check(monkeypatch, (500, body), (500, body))
    assert "can't run this model yet" in said
    # Asked again the way a chat would: only what a chat runs into counts.
    assert asked[1]["options"]["num_gpu"] == 99 and asked[1]["options"]["num_ctx"] == 32768
    assert _check(monkeypatch, (500, body), (200, ""))[0] == ""
    # Ollama busy isn't the model's fault, and no reason to say that it runs either.
    assert _check(monkeypatch, (503, "busy"))[0] is None
    no_room = '{"error":"model requires more system memory (21.3 GiB) than is available (9 GiB)"}'
    assert _check(monkeypatch, (500, no_room))[0] is None


def test_load_check_knows_a_file_ollama_cannot_read(monkeypatch):
    # Ollama 0.40.25's own words for a Q4_0_4_4 file; the row used to say "Ready to use".
    body = (
        '{"error":"read GGUF metadata \\"/m/blobs/sha256-1f2e\\": unsupported tensor '
        '\\"blk.0.ffn_down.weight\\" size overflows"}'
    )
    said, _ = _check(monkeypatch, (500, body), (500, body))
    assert said.startswith("Ollama can't run this model yet")
    assert "unsupported tensor" in said and "sha256" not in said and "{" not in said


def test_load_check_stops_the_load_when_nobody_waits_for_it(monkeypatch):
    import socket

    from cagentic import ollama_client

    server = socket.create_server(("127.0.0.1", 0))
    client = OllamaClient(f"http://127.0.0.1:{server.getsockname()[1]}")
    for limit in (60.0, 0.3):  # cancelled, and taking too long
        monkeypatch.setattr(ollama_client, "LOAD_CHECK_LIMIT", limit)
        cancel, said = threading.Event(), []
        thread = threading.Thread(
            target=lambda c=cancel, s=said: s.append(client.load_check("big", c)), daemon=True
        )
        thread.start()
        conn, _ = server.accept()
        conn.settimeout(5)
        assert conn.recv(4096).startswith(b"POST /api/generate")
        if limit > 1:
            cancel.set()
        thread.join(5)
        assert said == [None]
        while conn.recv(4096):  # b"": the connection is closed, which is what stops Ollama
            pass
        conn.close()
    server.close()


@pytest.mark.parametrize(
    "message, words, retryable",
    [
        ("pull model manifest: file does not exist", "wasn't found", False),
        # Its small files answer 404 at Hugging Face; "check the name" was no help at all.
        ("file does not exist", "one of its files is missing", False),
        (
            "HTTP 400: The specified repository contains sharded GGUF. Ollama does not support this yet.",
            "several files",
            False,
        ),
        ('pull model manifest: 401: {"error":"Invalid username or password."}', "gated", False),
        (
            "write C:\\Users\\m\\.ollama\\models\\blobs\\sha256-1: There is not enough space on the disk.",
            "disk space",
            False,
        ),
        (
            'Get "https://registry.ollama.ai/v2/": tls: failed to verify certificate: x509: certificate signed by unknown authority',
            "certificate",
            False,
        ),
        (
            "digest mismatch, file must be downloaded again: want sha256:9f403b1, got sha256:aa401c",
            "damaged",
            True,
        ),
        ("dial tcp: lookup registry.ollama.ai: no such host", "internet", True),
        ("nothing is listening at http://localhost:11434", "isn't running", True),
        ("429 Too Many Requests", "limiting", True),
        (
            "open sha256-x-partial: The process cannot access the file because it is being used by another process.",
            "antivirus",
            True,
        ),
        (
            "context deadline exceeded (Client.Timeout exceeded while awaiting headers)",
            "dropped",
            True,
        ),
    ],
)
def test_pull_errors_are_explained(message, words, retryable):
    text, can_retry = model_hub.explain_pull_error(message)
    assert words in text
    assert can_retry is retryable


@pytest.mark.parametrize(
    "message, words, retryable",
    [
        # Each of these is what Ollama 0.40.25 really answered to a registry made to fail
        # that way (Mete, Dec 2026: "i just keep getting errors"). They used to be shown raw.
        ("http: no Location header in response", "doesn't accept", True),
        (
            'pull model manifest: realm host "" does not match original host "huggingface.co"',
            "gated",
            False,
        ),
        (
            'pull model manifest: realm host "huggingface.co" does not match original host "hf.co"',
            "gated",
            False,
        ),
        (
            'pull model manifest: realm host "10.0.0.1" does not match original host "hf.co"',
            "VPN",
            True,
        ),
        (
            "pull model manifest: invalid character '<' looking for beginning of value",
            "sign-in page",
            True,
        ),
        ("pull model manifest: unexpected end of JSON input", "sign-in page", True),
        ("pull model manifest: 520: error code: 520", "having problems", True),
        ("pull model manifest: 451: Unavailable For Legal Reasons", "where you are", False),
        ("model requires ollama version 0.41.0 or newer", "newer Ollama", False),
        ("invalid character '\\x00' looking for beginning of value", "-partial", False),
        ("EOF", "-partial", False),
        # Go's Windows network errors. The first was read as "Ollama isn't running".
        (
            "dial tcp 104.21.75.227:443: connectex: No connection could be made because the "
            "target machine actively refused it.",
            "can't reach the download server",
            True,
        ),
        (
            "wsarecv: An established connection was aborted by the software in your host machine.",
            "dropped",
            True,
        ),
        ("open D:\\m\\blobs: The system cannot find the path specified.", "models folder", False),
        (
            "dial tcp 104.21.75.227:443: connect: permission denied",
            "can't reach the download server",
            True,
        ),
    ],
)
def test_errors_that_used_to_be_shown_raw(message, words, retryable):
    text, can_retry = model_hub.explain_pull_error(message)
    assert words in text and can_retry is retryable


@pytest.mark.parametrize(
    "message, can_retry",
    [
        # Retry was offered for a name that doesn't exist, where it can only fail again.
        ("pull model manifest: file does not exist", False),
        ("invalid model name", False),
        ('400: {"error":"The specified tag is not a valid quantization scheme."}', False),
        ("HTTP 400: The specified repository contains sharded GGUF.", False),
        ("split model is gated on huggingface", False),
        ("this repository is not GGUF", False),
        ("pull model manifest: 451: Unavailable For Legal Reasons", False),
        # Here the person can change something first, or it passes by itself.
        ("write sha256-1-partial: no space left on device", True),
        ("pull model manifest: 412: requires a newer version of Ollama", True),
        ('pull model manifest: 401: {"error":"Invalid username or password."}', True),
        ("x509: certificate signed by unknown authority", True),
        ("dial tcp: lookup registry.ollama.ai: no such host", True),
        ("flux capacitor: 0x88 desynchronised", True),
    ],
)
def test_retry_is_offered_only_where_it_can_help(message, can_retry):
    problem = model_hub.pull_problem(message)
    assert problem.can_retry is can_retry
    assert can_retry or "try again" not in problem.text.lower()


def test_an_error_nobody_has_met_is_retried_and_never_shown_raw():
    text, can_retry = model_hub.explain_pull_error("flux capacitor: 0x88 desynchronised")
    assert "flux" not in text and can_retry


@pytest.mark.parametrize(
    "pasted, name",
    [
        ("qwen3:8b", "qwen3:8b"),
        ("  ollama run hf.co/a/B-GGUF:Q4_K_M ", "hf.co/a/B-GGUF:Q4_K_M"),
        ("ollama pull llama3.2", "llama3.2"),
        ("https://ollama.com/library/qwen3:8b", "qwen3:8b"),
        ("https://ollama.com/someone/model", "someone/model"),
        ("https://huggingface.co/a/B-GGUF?library=x", "hf.co/a/B-GGUF"),
        ("https://huggingface.co/a/B-GGUF/tree/main", "hf.co/a/B-GGUF"),
        ("https://huggingface.co/a/B/blob/main/B-Q4.gguf", "hf.co/a/B:B-Q4.gguf"),
        ("unsloth/Qwen3-8B-GGUF:Q4_K_M", "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M"),
        ("../../etc", "../../etc"),
    ],
)
def test_a_pasted_command_or_address_becomes_a_model_name(pasted, name):
    assert model_hub.clean_model_name(pasted) == name


def test_a_failed_download_stays_listed_until_dismissed():
    manager = _manager(_Script([{"error": "pull model manifest: file does not exist"}]))
    manager.start("nope")
    _wait(manager, "nope", "error")
    manager._pulls["nope"]["finished"] -= 3600
    assert manager.list()[0]["error"]
    manager.dismiss("nope")
    assert manager.list() == []


# -- pull_repair: what no retry gets past


class _Store:
    host = "http://127.0.0.1:11434"

    def __init__(self):
        self.blobs = {}

    def has_blob(self, digest):
        return digest in self.blobs

    def put_blob(self, digest, data):
        self.blobs[digest] = data


def _hub(monkeypatch, files, weights=12 << 30):
    import hashlib

    digests = {"sha256:" + hashlib.sha256(f).hexdigest(): f for f in files}
    big = "sha256:" + "0" * 64
    layers = [{"digest": big, "size": weights}]
    layers += [{"digest": d, "size": len(f)} for d, f in digests.items()]
    asked = []

    def get(url, limit, accept="*/*"):
        asked.append(url)
        if "/manifests/" in url:
            return json.dumps({"layers": layers[:-1], "config": layers[-1]}).encode()
        return digests[url.rsplit("/", 1)[1]]

    monkeypatch.setattr(pull_repair, "_get", get)
    return digests, asked


def test_small_hugging_face_files_are_handed_to_ollama_first(monkeypatch):
    # Mete, Dec 2026: 12.5 GB downloaded, then "http: no Location header in response" on
    # an 11 KB LICENSE, which Hugging Face serves without the redirect Ollama insists on.
    digests, asked = _hub(monkeypatch, [b"LICENSE text", b"{{ template }}", b"{}"])
    store = _Store()
    plan = pull_repair.plan("hf.co/a/B-GGUF:IQ3_S")
    assert pull_repair.hand_over_small_files(store, plan) == 3
    assert store.blobs == digests  # and never the weights
    assert asked[0] == "https://huggingface.co/v2/a/B-GGUF/manifests/IQ3_S"
    assert pull_repair.hand_over_small_files(store, plan) == 0


def test_a_small_file_that_fails_its_checksum_is_not_handed_over(monkeypatch):
    digests, _ = _hub(monkeypatch, [b"good"])
    real = pull_repair._get
    monkeypatch.setattr(
        pull_repair, "_get", lambda u, *a: real(u, *a) if "manifests" in u else b"evil"
    )
    store = _Store()
    assert pull_repair.hand_over_small_files(store, pull_repair.plan("hf.co/a/b")) == 0
    assert store.blobs == {}


def test_the_files_of_library_models_are_left_to_ollama(monkeypatch):
    _digests, asked = _hub(monkeypatch, [b"LICENSE text"])
    for name in ("qwen3:8b", "someone/model:x"):
        assert pull_repair.hand_over_small_files(_Store(), pull_repair.plan(name)) == 0
    assert [url for url in asked if "huggingface" in url or "/blobs/" in url] == []


def test_damaged_leftovers_are_cleared_and_healthy_ones_kept(tmp_path, monkeypatch):
    # A power cut leaves Ollama's notes on a half-finished file empty or zeroed, and every
    # later try then failed on reading them.
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    monkeypatch.setattr(pull_repair.Path, "home", lambda: tmp_path / "home")
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    bad, good = "sha256-" + "a" * 64, "sha256-" + "b" * 64
    for name, body in {
        bad: b"a finished file",
        f"{bad}-partial": b"x",
        f"{bad}-partial-0": b"\0" * 46,
        f"{bad}-partial-1": b'{"N":1}',
        f"{good}-partial": b"x",
        f"{good}-partial-0": b'{"N":0}',
        "notes.txt": b"",
    }.items():
        (blobs / name).write_bytes(body)
    assert pull_repair.clear_damaged_leftovers("http://example.com:11434", settle=0) == 0
    assert pull_repair.clear_damaged_leftovers("http://127.0.0.1:11434", settle=0) == 1
    left = {p.name for p in blobs.iterdir()}
    assert left == {bad, f"{good}-partial", f"{good}-partial-0", "notes.txt"}


def test_the_download_goes_on_after_a_repair_but_repairs_only_once():
    repairs = []
    script = _Script([{"error": "EOF"}], [{"status": "success"}])
    manager = _manager(script, repair=lambda: repairs.append(1) or 1)
    manager.start("phi4")
    _wait(manager, "phi4", "done")
    script = _Script([{"error": "EOF"}], [{"error": "EOF"}])
    manager = _manager(script, repair=lambda: repairs.append(1) or 1)
    manager.start("phi4")
    assert "-partial" in _wait(manager, "phi4", "error")["error"]
    assert len(repairs) == 2


def test_a_registry_that_does_not_answer_is_asked_once_per_try(monkeypatch, tmp_path):
    # It was asked again for the small files right after, and 30 seconds of silence became 60.
    asked = []

    def get(url, *_a):
        asked.append(url)
        raise TimeoutError("read timed out")

    monkeypatch.setattr(pull_repair, "_get", get)
    monkeypatch.setattr(model_hub, "split_files", lambda _model: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    class _Pulls(_Store):
        def list_models_detailed(self):
            return []

        def pull_stream(self, _model):
            yield {"status": "success"}

    manager = model_hub.ollama_downloads(_Pulls)
    manager.start("hf.co/a/b", anyway=True)
    _wait(manager, "hf.co/a/b", "done")  # and Ollama is asked all the same
    assert asked == ["https://huggingface.co/v2/a/b/manifests/latest"]


def test_ollama_going_away_mid_download_is_retried(monkeypatch):
    # It arrives as a ChunkedEncodingError, whose text no rule knew: shown raw, given up on.
    import requests

    class _Dies(_Resp):
        def iter_lines(self):
            yield b'{"status": "pulling manifest"}'
            raise requests.exceptions.ChunkedEncodingError("Response ended prematurely")

    monkeypatch.setattr("cagentic.ollama_client.requests.post", lambda *a, **k: _Dies())
    with pytest.raises(OllamaError) as err:
        list(OllamaClient().pull_stream("qwen3:8b"))
    text, can_retry = model_hub.explain_pull_error(str(err.value))
    assert "closed or restarted" in text and can_retry


def test_a_digest_that_contains_403_is_not_a_gated_repo():
    text, _ = model_hub.explain_pull_error(
        "verifying sha256 digest sha256-9f403b2c failed: unexpected EOF"
    )
    assert "gated" not in text


# ------------------------------------------------------------ Ollama client --


class _Resp:
    def __init__(self, status=200, lines=(), text=""):
        self.status_code = status
        self._lines = [json.dumps(x).encode() if isinstance(x, dict) else x for x in lines]
        self.text = text
        self.closed = False

    def iter_lines(self):
        yield from self._lines

    def json(self):
        return json.loads(self.text)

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


def test_pull_stream_relays_ollamas_own_error_text(monkeypatch):
    body = '{"error":"pull model manifest: file does not exist"}'
    monkeypatch.setattr(
        "cagentic.ollama_client.requests.post", lambda *a, **k: _Resp(status=404, text=body)
    )
    with pytest.raises(OllamaError) as err:
        list(OllamaClient().pull_stream("nope:1b"))
    assert "file does not exist" in str(err.value)
    assert "ollama pull" not in str(err.value)  # the chat-side advice made no sense here


def test_pull_stream_says_when_nothing_is_listening(monkeypatch):
    import requests

    from cagentic.ollama_client import OllamaUnreachableError

    def refuse(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("cagentic.ollama_client.requests.post", refuse)
    with pytest.raises(OllamaUnreachableError):
        list(OllamaClient().pull_stream("qwen3:8b"))


def test_deleting_a_model_that_is_already_gone_is_no_failure(monkeypatch):
    # Deleted in a terminal a second ago, or by the other window: gone is what was asked for.
    said = _Resp(status=404, text='{"error":"model \'nope:1b\' not found"}')
    monkeypatch.setattr("cagentic.ollama_client.requests.delete", lambda *a, **k: said)
    OllamaClient().delete_model("nope:1b")
    said.text = "404 page not found"  # and this isn't Ollama's
    with pytest.raises(OllamaError, match="isn't Ollama"):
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


def test_a_model_made_here_is_not_promised_a_second_download(gateway, monkeypatch):
    # "You can download it again later", in the question before deleting somebody's own model.
    names = ["llama3.2:3b", "hf.co/a/B-GGUF:Q4_K_M", "someone/tuned:7b", "my-pirate", "imported"]
    made_from = {"my-pirate": {"parent_model": "llama3.2:3b"}, "llama3.2:3b": {"parent_model": ""}}
    rows = [{"name": name, "details": made_from.get(name, {})} for name in names]
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda self: rows)
    again = {m["name"]: m["again"] for m in gateway.installed_models()["models"]}
    assert again == dict(zip(names, [True, True, True, False, False], strict=True))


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


def test_an_installed_file_is_named_as_its_maker_names_it(gateway, monkeypatch):
    """Ollama says "unknown" for a quantization it has no number for, or the nearest it has."""
    glimmer, qwen = "hf.co/a/Glimmer-GGUF:IQ3_S", "hf.co/unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL"
    said = {
        glimmer: {"quantization_level": "unknown", "context_length": 262144},
        qwen: {"quantization_level": "Q4_K_M", "context_length": 8192},
        "hf.co/a/b:latest": {"quantization_level": "Q4_K_M"},
        "mine:q8_0": {"quantization_level": "Q4_K_M"},  # only a name that somebody typed
        "other": {"quantization_level": "unknown"},
    }
    rows = [{"name": n, "size": 16, "details": d, "digest": "a" * 64} for n, d in said.items()]
    rows[0]["loads_size"] = 12
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda self: rows)
    gateway.config["ollama"] = {"num_ctx": 65536}
    here = {m["name"]: m for m in gateway.installed_models()["models"]}
    quants = [here[name]["quant"] for name in said]
    assert quants == ["IQ3_S", "UD-Q4_K_XL", "Q4_K_M", "Q4_K_M", ""]
    first = here[glimmer]
    assert (first["longest"], first["context"], first["pictures"]) == (262144, 65536, 4)
    assert first["digest"] == "a" * 12
    assert here[qwen]["context"] == 8192  # it takes no more than that


@pytest.fixture()
def installed(monkeypatch):
    """An Ollama that holds these models, some of them in memory, and lets them be deleted."""
    from cagentic import providers

    class Store:
        names = ["llama3.2:3b", "qwen3:8b"]
        sizes: dict[str, int] = {}
        loaded: list[str] = []
        order: list[tuple[str, str]] = []

    store = Store()
    store.names, store.loaded, store.order, store.sizes = list(Store.names), [], [], {}

    def delete(_self, name):
        assert name not in store.loaded, "Windows keeps a file a running model has open"
        store.order.append(("delete", name))
        store.names.remove(name)

    def unload(_self, name, **_k):
        store.order.append(("unload", name))
        store.loaded.remove(name)
        return True

    def detailed(_self):
        return [
            {
                "name": n,
                "size": store.sizes.get(n, 1),
                "remote_host": "x" * n.endswith("cloud"),
            }
            for n in store.names
        ]

    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    monkeypatch.setattr(OllamaClient, "list_models_detailed", detailed)
    monkeypatch.setattr(OllamaClient, "list_models", lambda _self: list(store.names))
    monkeypatch.setattr(
        OllamaClient, "loaded_models", lambda _self, **_k: [{"name": n} for n in store.loaded]
    )
    monkeypatch.setattr(OllamaClient, "unload", unload)
    monkeypatch.setattr(OllamaClient, "delete_model", delete)
    return store


def _offered(gateway) -> dict[str, dict]:
    return {m["spec"]: m for g in gateway.model_catalog()["groups"] for m in g["models"]}


def test_a_model_removed_in_a_terminal_leaves_every_list(gateway, installed):
    # The names were asked for at start and after a download, and the menu added what Ollama
    # said now to them: `ollama rm` left a model on offer until the app was restarted.
    gateway._refresh_model_list()
    assert list(_offered(gateway)) == ["llama3.2:3b", "qwen3:8b"]
    installed.names = ["llama3.2:3b", "brand-new:1b"]
    assert list(_offered(gateway)) == ["llama3.2:3b", "brand-new:1b"]
    settings = gateway.get_settings()
    assert settings["models"] == gateway.presence()["models"] == ["llama3.2:3b", "brand-new:1b"]
    assert settings["providers"]["ollama"]["models"] == 2


def test_the_model_command_knows_the_models_of_the_menu(gateway, installed, monkeypatch):
    from cagentic import gateway as gateway_module

    # It had a list of its own, with models that can't chat. In it "llama" fitted every model,
    # because "ollama" contains it, and "qwen3" was a question though Ollama means qwen3:latest.
    installed.names = ["llama3.2:3b", "qwen3:latest", "qwen3:8b", "nomic-embed-text:latest"]
    monkeypatch.setattr(gateway_module, "can_chat", lambda m: "embed" not in m["name"])
    assert gateway.handle_cmd("models")["models"] == list(_offered(gateway)) != installed.names

    def chosen(typed: str) -> str:
        return gateway.handle_cmd("model", *typed.split(" ", 1)).get("model", "")

    assert chosen("llama") == "llama3.2:3b"
    assert chosen("qwen3") == "qwen3:latest"
    assert chosen("qwen 8b") == "qwen3:8b"
    assert chosen("1") == "llama3.2:3b" == gateway._model_spec

    several = gateway.handle_cmd("model", "qwen")
    assert not several["ok"] and several["models"] == ["qwen3:latest", "qwen3:8b"]
    assert "Type more of the name" in several["text"] and "3. Qwen3 8B" in several["text"]
    # Named as the menu names them, and by that name they are found.
    assert "2. Qwen3\n  3. Qwen3 8B" in gateway.handle_cmd("models")["text"]
    assert chosen("Qwen3 8B") == "qwen3:8b" and chosen("Llama 3.2 3B") == "llama3.2:3b"
    assert "Llama 3.2 3B" in gateway.handle_cmd("model")["text"]
    assert "isn't on this computer" in gateway.handle_cmd("model", "mistral")["text"]
    assert "no model 9" in gateway.handle_cmd("model", "9")["text"]
    assert gateway._model_spec == "llama3.2:3b"

    # Nobody can say with Ollama off, and a slip of the finger became the model of every new chat.
    def down(_self):
        raise OllamaError("Ollama isn't running")

    monkeypatch.setattr(OllamaClient, "list_models_detailed", down)
    assert "No model here is called qwne3" in gateway.handle_cmd("model", "qwne3")["text"]
    assert gateway._model_spec == "llama3.2:3b"
    assert chosen("qwen3") == "qwen3:latest"


def test_what_ollama_last_said_stands_in_while_it_is_off(gateway, installed, monkeypatch):
    before = _offered(gateway)
    assert before["qwen3:8b"]["size"] == 1

    def down(_self):
        raise OllamaError("Ollama isn't running")

    monkeypatch.setattr(OllamaClient, "list_models_detailed", down)
    monkeypatch.setattr(OllamaClient, "list_models", down)
    # Saving a cloud key asks everybody again, and used to forget the local models over it.
    gateway._refresh_model_list()
    assert gateway.model_catalog()["local_available"] is False
    assert _offered(gateway) == before
    assert gateway.get_settings()["models"] == list(before)
    # They say nothing about the models of another computer.
    gateway.config["host"] = "http://192.0.2.7:11434"
    gateway._refresh_model_list()
    assert list(_offered(gateway)) == ["llama3.2:3b"]


def test_an_idle_selected_model_can_be_deleted(gateway, installed):
    installed.loaded = ["llama3.2:3b"]  # still in memory from the last reply
    result, status = gateway.delete_local_model("llama3.2:3b")
    assert status == 200, result
    assert installed.order == [("unload", "llama3.2:3b"), ("delete", "llama3.2:3b")]
    assert result["switched"] and result["model"] == gateway._model_spec == "qwen3:8b"
    assert gateway.engine.model == gateway.agent.model == gateway.config["model"] == "qwen3:8b"
    assert not gateway._turn_lock.locked()


def test_a_model_writing_a_reply_is_not_deleted(gateway, installed):
    with gateway._turn_lock:
        result, status = gateway.delete_local_model("ollama:llama3.2:3b")
        assert status == 409 and "message is being answered" in result["error"]
        # Another model has nothing to do with that reply.
        result, status = gateway.delete_local_model("qwen3:8b")
    assert status == 200 and "switched" not in result
    assert installed.names == ["llama3.2:3b"] and gateway._model_spec == "llama3.2:3b"


def test_a_failed_delete_changes_nothing(gateway, installed, monkeypatch):
    def refuse(_self, _name):
        raise OllamaError("no")

    monkeypatch.setattr(OllamaClient, "delete_model", refuse)
    assert gateway.delete_local_model("llama3.2:3b") == ({"error": "no"}, 502)
    assert gateway._model_spec == "llama3.2:3b" and not gateway._turn_lock.locked()


def test_a_delete_starts_an_ollama_that_is_off(gateway, monkeypatch):
    """It said "nothing is listening at http://localhost:11434 — start Ollama with `ollama serve`",
    where a load, a message and a download start it by themselves."""
    import socket

    from cagentic import desktop

    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    gateway.config["host"] = f"http://127.0.0.1:{port}"
    why, asked = "Ollama isn't installed on this computer.", []
    monkeypatch.setattr(desktop, "wake_ollama", lambda _client: why)
    said, status = gateway.delete_local_model("qwen3:8b")
    assert (said, status) == ({"error": f"Nothing was deleted. {why}"}, 502)
    why = ""  # it answered, and is gone again
    said, status = gateway.delete_local_model("qwen3:8b")
    assert status == 502 and said["error"].startswith("Ollama stopped again before")

    class Up(http.server.BaseHTTPRequestHandler):
        def do_DELETE(self):
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            body = b'{"models": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    started = []

    def comes_up(_client):
        started.append(http.server.ThreadingHTTPServer(("127.0.0.1", port), Up))
        threading.Thread(target=started[0].serve_forever, daemon=True).start()
        return ""

    monkeypatch.setattr(desktop, "wake_ollama", comes_up)
    try:
        said, status = gateway.delete_local_model("qwen3:8b")
    finally:
        for server in started:
            server.shutdown()
            server.server_close()
    assert status == 200, said
    assert asked == [{"model": "qwen3:8b"}] and len(started) == 1


def test_a_delete_asks_no_cloud_provider_anything(gateway, installed, monkeypatch):
    # Every provider was asked for its models after each delete, also after one that was refused,
    # and the click waited for the slowest of them.
    from cagentic import providers

    monkeypatch.setattr(providers, "check_cloud", lambda *_a, **_k: pytest.fail("asked a cloud"))
    gateway.config["providers"] = {"openai": {"api_key": "sk-x"}}
    listed, status = gateway.delete_local_model("qwen3:8b")
    assert status == 200 and [m["name"] for m in listed["models"]] == ["llama3.2:3b"]
    assert listed["settings"]["models"] == ["llama3.2:3b"]


def test_a_frozen_ollama_is_not_left_with_a_delete(gateway, monkeypatch):
    # The page heard "failed" after 40 seconds, and the model was gone when Ollama came to.
    import socket

    monkeypatch.setattr(OllamaClient, "ANSWERS_WITHIN", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as frozen:
        gateway.config["host"] = f"http://127.0.0.1:{frozen.getsockname()[1]}"
        began = time.monotonic()
        said, status = gateway.delete_local_model("qwen3:8b")
        assert time.monotonic() - began < 2
        assert status == 502
        assert said["error"] == (
            "Ollama isn't answering, so nothing was deleted. Try again in a moment."
        )
        frozen.settimeout(0.5)
        asked = []
        with contextlib.suppress(TimeoutError):
            while True:
                asked.append(frozen.accept()[0].recv(4096).split(b" HTTP")[0])
        assert not [a for a in asked if a.startswith((b"DELETE", b"POST"))]


def test_the_installed_list_does_not_wait_long_for_a_frozen_ollama(gateway, installed, monkeypatch):
    before = gateway.installed_models()["models"]
    comes_to = threading.Event()
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: comes_to.wait(20) or [])
    monkeypatch.setattr(type(gateway), "LIST_PATIENCE", 0.2)
    began = time.monotonic()
    try:
        said = gateway.installed_models()
        assert time.monotonic() - began < 1  # 16 seconds, one wait after the other
    finally:
        comes_to.set()
    assert said["available"] and said["models"] == before
    assert said["reason"] == "Ollama is taking long to answer."


def test_deleting_the_only_model_selects_none_and_never_a_cloud_one(gateway, installed):
    installed.names = ["llama3.2:3b", "glm-5:cloud", "nomic-embed-text:latest"]
    result, status = gateway.delete_local_model("llama3.2:3b")
    assert status == 200 and result["switched"] and result["model"] == ""
    assert gateway._model_spec == gateway.config["model"] == ""
    # The app has to keep working around the gap.
    assert gateway.bootstrap()["settings"]["model"] == ""
    assert "" not in gateway.bootstrap()["settings"]["models"]  # it read "1 model is ready"
    assert gateway.model_catalog()["active"] == ""
    assert gateway.tuning_status()["local"] is False
    assert "error" not in gateway.new_chat()
    installed.names.append("qwen3:8b")
    assert "error" not in gateway.set_model("qwen3:8b")


GB = hardware.GB


def _said_with(model: str, updated: float) -> None:
    """A saved chat in which *model* answered at *updated*."""
    from cagentic import sessions, storage

    chat = {**sessions.make(model), "messages": [{"role": "user", "content": "hi"}]}
    storage.put("sessions", chat["id"], {**chat, "updated_at": updated}, updated)


def test_after_a_delete_the_most_useful_model_answers(gateway, installed, monkeypatch):
    # It was the newest of the list: with Qwen3 0.6B deleted, a 70B one, at a word per second.
    pc = hardware.Hardware(ram=63 * GB, vram=16 * GB, gpu="RTX 5080")
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: pc)
    sizes = {
        "llama3.3:70b": 43 * GB,
        "qwen3:8b": 5 * GB,
        "gemma4:12b": 8 * GB,
        "mistral-small:24b": 25 * GB,
        "glm-5:cloud": 0,
        "nomic-embed-text:latest": GB // 4,
    }

    def after(*names: str) -> str:
        installed.names = ["llama3.2:3b", *names]
        return gateway.installed_models()["after_delete"]

    everything = list(sizes)
    installed.sizes = {**sizes, "llama3.2:3b": 2 * GB}
    # Nothing known but the sizes: the best that runs well, then the least slow, then none.
    assert after(*everything) == "gemma4:12b"
    assert after("llama3.3:70b", "mistral-small:24b") == "mistral-small:24b"
    assert after("glm-5:cloud", "nomic-embed-text:latest") == ""
    # One that has answered before is one they like, also when it is a slow one.
    _said_with("qwen3:8b", 100.0)
    _said_with("mistral-small:24b", 200.0)
    _said_with("openai:gpt-5", 300.0)  # a delete never sends the next message off this computer
    _said_with("llama3.2:3b", 400.0)  # and this is the one that goes
    assert after(*everything) == "mistral-small:24b"
    assert after("llama3.3:70b", "qwen3:8b", "gemma4:12b") == "qwen3:8b"
    # One that is in memory answers at once.
    installed.loaded = ["llama3.2:3b", "gemma4:12b"]
    gateway.model_memory._ollama.look(1.0)
    assert after(*everything) == "gemma4:12b"

    result, status = gateway.delete_local_model("llama3.2:3b")
    assert status == 200 and result["model"] == gateway.default_model == "gemma4:12b"


def test_a_look_at_the_installed_models_does_not_read_every_chat(gateway, installed, monkeypatch):
    # They were all read for the model of the last one, every 20 seconds and with the tab waiting:
    # with fifty long chats a second and a half each time.
    from cagentic import storage

    read: list[str] = []
    one, every = storage.text, storage.texts

    def text(namespace, key):
        read.extend([key] if namespace == "sessions" else [])
        return one(namespace, key)

    def texts(namespace):
        read.extend(key for key, _ in every(namespace) if namespace == "sessions")
        return every(namespace)

    monkeypatch.setattr(storage, "text", text)
    monkeypatch.setattr(storage, "texts", texts)
    installed.names = ["llama3.2:3b", "qwen3:8b", "gemma4:12b"]
    for date, model in ((300.0, "openai:gpt-5"), (200.0, "gemma4:12b"), (100.0, "qwen3:8b")):
        _said_with(model, date)
    assert gateway.installed_models()["after_delete"] == "gemma4:12b"
    assert len(read) == 2, "the last chat first, and none beyond the one that will do"
    assert gateway.installed_models()["after_delete"] == "gemma4:12b"
    assert len(read) == 2, "and none of them twice"
    _said_with("qwen3:8b", 400.0)
    assert gateway.installed_models()["after_delete"] == "qwen3:8b"


def test_a_delete_keeps_to_the_model_the_question_named(gateway, installed):
    installed.names = ["llama3.2:3b", "qwen3:8b", "gemma4:12b"]
    named = gateway.installed_models()["after_delete"]
    other = {"qwen3:8b": "gemma4:12b", "gemma4:12b": "qwen3:8b"}[named]
    # What is in memory, and with it the best one to go on with, changed while the question stood.
    installed.loaded = [other]
    gateway.model_memory._ollama.look(1.0)
    assert gateway.installed_models()["after_delete"] == other
    result, _ = gateway.delete_local_model("llama3.2:3b", then=named)
    assert result["model"] == named
    # Unless that one is gone as well by now.
    result, _ = gateway.delete_local_model(named, then="deleted-too:1b")
    assert result["model"] == other


def test_a_model_that_this_ollama_cannot_run_never_takes_over(gateway, installed, monkeypatch):
    from cagentic import ollama_support

    installed.names = ["llama3.2:3b", "qwen99:8b"]
    monkeypatch.setattr(
        ollama_support,
        "installed_problem",
        lambda _client, name, *_a, **_k: "needs a newer Ollama" if "qwen99" in name else "",
    )
    listed = gateway.installed_models()
    assert [bool(m["unsupported"]) for m in listed["models"]] == [False, True]
    assert listed["after_delete"] == ""
    result, status = gateway.delete_local_model("llama3.2:3b")
    assert status == 200 and result["model"] == ""


def test_a_deleted_model_is_not_what_new_chats_begin_with(gateway, installed):
    # An old chat was open, with a model of its own. Settings went on showing the deleted one as
    # the default, and the next chat took the open chat's model, also one of a cloud provider.
    gateway._refresh_model_list()
    assert "error" not in gateway.set_model("qwen3:8b")
    gateway._activate_model("llama3.2:3b")  # as opening a chat does
    installed.names.append("gemma4:12b")
    result, status = gateway.delete_local_model("qwen3:8b")
    assert status == 200 and "switched" not in result and gateway.model == "llama3.2:3b"
    assert gateway.default_model == result["settings"]["default_model"] != "qwen3:8b"
    assert gateway.default_model in installed.names
    assert gateway.new_chat()["model"] == gateway.default_model


@pytest.fixture
def pulls(gateway, installed, monkeypatch):
    """The gateway's own downloads, from an Ollama that installs whatever it is asked for."""
    from cagentic import ollama_support

    def pull(_self, model):
        yield {"status": "pulling manifest"}
        pulls.gate.wait(5)
        installed.names.append(model)
        yield {"status": "success"}

    monkeypatch.setattr(OllamaClient, "pull_stream", pull)
    monkeypatch.setattr(OllamaClient, "models_folder", lambda _self: None)
    monkeypatch.setattr(OllamaClient, "architecture", lambda _self, _model: "")
    monkeypatch.setattr(OllamaClient, "version", lambda _self: (0, 40, 25))
    monkeypatch.setattr(OllamaClient, "load_check", lambda _self, _model, _cancel=None: pulls.why)
    monkeypatch.setattr(ollama_support, "why_not", lambda *_a: "")
    monkeypatch.setattr(model_hub, "architecture", lambda _model: "")
    monkeypatch.setattr(model_hub, "split_files", lambda _model: None)
    monkeypatch.setattr(gateway.pulls, "_plan", lambda _model: None)
    installed.names.clear()
    gateway._select_no_model()
    pulls = SimpleNamespace(gate=threading.Event(), why=None, seen=[])
    real = gateway.pulls._update

    def update(run, **changes):
        real(run, **changes)
        if changes.get("state") == "done":
            pulls.seen.append(gateway._model_spec)

    monkeypatch.setattr(gateway.pulls, "_update", update)
    return pulls


def test_the_question_before_quitting_names_what_would_be_lost(gateway, monkeypatch):
    def warning(*running, big=()):
        # The label is what the page or the terminal called it as the download began.
        rows = [
            {"model": m, "label": "?", "state": "running", "completed": n * MB, "total": of * MB}
            for m, n, of in (*running, *big)
        ]
        monkeypatch.setattr(gateway.pulls, "unfinished", lambda: rows[: len(running)])
        monkeypatch.setattr(gateway.big_pulls, "unfinished", lambda: rows[len(running) :])
        return gateway.quit_warning()

    assert warning() == ""
    deleted = "If you quit now, what has arrived is deleted."
    assert warning(("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M", 15500, 36000)) == (
        f"Qwen3 8B is still downloading: 43%, 15.5 GB of 36 GB. {deleted}"
    )
    again = "If you quit now, it has to be started again."
    assert warning(("qwen3:8b", 0, 0)) == f"Qwen3 8B is still downloading. {again}"
    assert warning(("A", 1, 2), ("B", 0, 0), big=[("C", 999, 1000)]) == (
        f"3 models are still downloading: A (50%), B (0%) and C (99%). {deleted}"
    )
    assert warning(*[(name, 1, 4) for name in "ABCDE"]) == (
        f"5 models are still downloading: A (25%), B (25%), C (25%) and 2 more. {deleted}"
    )


def test_the_first_model_is_chosen_when_its_download_is_ready(gateway, pulls):
    # The home screen offers a first model, and nobody should have to choose it a second time.
    gateway.start_pull("phi4:14b", "Phi 4")
    pulls.gate.set()
    _until(lambda: gateway.list_pulls()[0]["state"] == "done")
    assert pulls.seen == ["phi4:14b"]  # by the time the page asks what is chosen, it is
    assert gateway._model_spec == gateway.config["model"] == gateway.agent.model == "phi4:14b"
    # The second one is only ready.
    gateway.start_pull("qwen3:8b")
    _until(lambda: [r["state"] for r in gateway.list_pulls()] == ["done", "done"])
    assert gateway._model_spec == "phi4:14b"


def test_a_choice_made_during_the_first_download_stands(gateway, pulls, installed):
    gateway.start_pull("phi4:14b")
    installed.names.append("qwen3:8b")
    gateway.set_model("qwen3:8b")
    pulls.gate.set()
    _until(lambda: gateway.list_pulls()[0]["state"] == "done")
    assert gateway._model_spec == "qwen3:8b"


@pytest.mark.parametrize("name", ["nomic-embed-text:latest", "glm-5:cloud", "hf.co/a/b:Q4"])
def test_what_cannot_chat_here_is_never_chosen_by_itself(gateway, pulls, name):
    # An embedding model, one that would send the first message to a company, and one that
    # Ollama turns out not to run.
    pulls.why = "Ollama can't run this model yet." if name.startswith("hf.co/") else None
    gateway.start_pull(name)
    pulls.gate.set()
    _until(lambda: gateway.list_pulls()[0]["state"] == "done")
    assert gateway._model_spec == gateway.config["model"] == ""


def _saved_chat(model: str) -> str:
    from cagentic import sessions

    chat = sessions.make(model)
    chat["messages"] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    sessions.save(chat)
    return chat["id"]


def test_a_chat_whose_model_was_deleted_opens_with_the_selected_one(gateway, installed):
    gone, here = _saved_chat("gone:1b"), _saved_chat("qwen3:8b")
    opened = gateway.load_chat(gone)
    # Another model answered from then on, and nothing said so.
    assert opened["model"] == "llama3.2:3b"
    assert opened["stands_in_for"] == {"model": "gone:1b", "why": "gone"}
    opened = gateway.load_chat(here)
    assert opened["model"] == "qwen3:8b" and "stands_in_for" not in opened
    # It is still that chat's own, for when it is back.
    installed.names.append("gone:1b")
    opened = gateway.load_chat(gone)
    assert opened["model"] == "gone:1b" and "stands_in_for" not in opened
    # Also when it goes while its chat is open.
    result, _status = gateway.delete_local_model("gone:1b")
    assert result["model"] == gateway.model == gateway.current_chat()["model"] != "gone:1b"
    assert gateway.current_chat()["stands_in_for"]["model"] == "gone:1b"
    # Until somebody chooses another one for it.
    gateway.set_model("qwen3:8b")
    assert "stands_in_for" not in gateway.current_chat()


def test_a_local_chat_is_not_handed_to_a_cloud_model_because_its_own_is_gone(
    gateway, installed, monkeypatch
):
    from cagentic import providers

    gone = _saved_chat("gone:1b")
    monkeypatch.setitem(gateway.config, "providers", {"openai": {"api_key": "sk-0123456789"}})
    monkeypatch.setattr(providers, "look_again", lambda _cfg: None)
    assert "error" not in gateway.set_model("openai:gpt-5.6")
    # What was said to a model on this computer went to OpenAI with the next message.
    opened = gateway.load_chat(gone)
    assert opened["model"] in installed.names
    assert gateway.default_model == "openai:gpt-5.6"  # which is what new chats go on with
    # With nothing else to answer it is said, before anything is sent.
    installed.names.clear()
    opened = gateway.load_chat(_saved_chat("gone:2b"))
    assert opened["model"] == "openai:gpt-5.6" and opened["stands_in_for"]["why"] == "gone"


def test_a_chat_goes_back_to_its_cloud_model_when_the_key_is_back(gateway, installed, monkeypatch):
    from cagentic import providers

    monkeypatch.setattr(providers, "_CLOUDS", {})
    works = providers.Cloud("works", models=("openai:gpt-5.6",))
    monkeypatch.setattr(providers, "_ask_cloud", lambda *_a: works)
    chat = _saved_chat("openai:gpt-5.6")
    gateway.update_settings({"openai_api_key": "sk-0123456789"})
    assert gateway.load_chat(chat)["model"] == "openai:gpt-5.6"
    gateway.update_settings({"openai_api_key": ""})
    now = gateway.current_chat()
    assert now["model"] in installed.names
    assert now["stands_in_for"] == {"model": "openai:gpt-5.6", "why": "no_key"}
    assert gateway.load_chat(chat)["stands_in_for"]["why"] == "no_key"
    gateway.update_settings({"openai_api_key": "sk-9876543210"})
    now = gateway.current_chat()
    assert now["model"] == "openai:gpt-5.6" and "stands_in_for" not in now
    assert gateway.engine.client.api_key == "sk-9876543210"


def test_opening_a_chat_does_not_wait_for_a_frozen_ollama(gateway, installed, monkeypatch):
    gateway._refresh_model_list()
    chat = _saved_chat("gone:1b")
    frozen = threading.Event()
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: frozen.wait(20) and [])
    monkeypatch.setattr(OllamaClient, "list_models", lambda _self: frozen.wait(20) and [])
    began = time.monotonic()
    # Nobody knows whether its model is there, so it stays.
    assert gateway.load_chat(chat)["model"] == "gone:1b"
    assert time.monotonic() - began < 3
    frozen.set()


class _Downloaded:
    """An Ollama with one model just downloaded; what the check afterwards does to it."""

    def __init__(self, name, architecture="llama", size=20 * 1024**3):
        self.row, self.kind = {"name": name, "size": size}, architecture
        self.loads = 0

    def list_models_detailed(self):
        return [self.row]

    def architecture(self, _model):
        return self.kind

    def version(self):
        return (0, 40, 25)

    def load_check(self, _model, _cancel=None):
        self.loads += 1
        return ""


@pytest.mark.parametrize(
    "name, in_memory, answering, loads",
    [
        ("hf.co/a/b:Q4_K_M", [], False, 1),
        ("qwen3:8b", [], False, 0),  # Ollama's own library: only its kind is looked at
        # A small one may fit beside it. Whether Ollama then keeps both, only Ollama knows.
        ("hf.co/a/b:Q4_K_M", [4], False, 0),
        ("hf.co/a/b:Q4_K_M", [], True, 0),
    ],
)
def test_the_check_after_a_download_never_pushes_a_model_out_of_memory(
    gateway, monkeypatch, name, in_memory, answering, loads
):
    from cagentic import gateway as gateway_module

    client = _Downloaded(name)
    rows = [{"name": "x", "state": "loaded", "size": n * 1024**3} for n in in_memory]
    monkeypatch.setattr(gateway_module, "_build_client", lambda *_a: client)
    monkeypatch.setattr(gateway_module.ollama_support, "why_not", lambda *_a: "")
    monkeypatch.setattr(gateway, "memory_status", lambda: {"models": rows})
    monkeypatch.setattr(gateway, "_answering", lambda: answering)
    assert gateway.pulls._load_check(name, threading.Event()) is None
    assert client.loads == loads


@pytest.mark.parametrize("who", ["a message", "Use, on this very model", "Load, on another one"])
def test_the_check_after_a_download_makes_way_for_whoever_needs_a_model(gateway, monkeypatch, who):
    # The file is loaded without its graphics layers. Whoever wanted a model in that minute
    # waited until it had been read to its end, and then for their own.
    from cagentic import gateway as gateway_module

    name = "hf.co/a/b:Q4_K_M"
    client, rows, busy, stopped = _Downloaded(name), [], [], []
    monkeypatch.setattr(model_hub._UntilNeeded, "LOOK_EVERY", 0.0)
    monkeypatch.setattr(gateway_module, "_build_client", lambda *_a: client)
    monkeypatch.setattr(gateway_module.ollama_support, "why_not", lambda *_a: "")
    monkeypatch.setattr(gateway, "memory_status", lambda: {"models": rows})
    monkeypatch.setattr(gateway, "_answering", lambda: bool(busy))

    def load_check(_model, cancel):
        rows.append({"name": name, "state": "loaded"})  # as Ollama lists what is being tried
        assert not cancel.is_set()
        if who == "a message":
            busy.append(True)
        else:
            rows.append({"name": name if "this" in who else "x", "state": "loading"})
        stopped.append(cancel.is_set())
        return None

    client.load_check = load_check
    assert gateway.pulls._load_check(name, threading.Event()) is None
    assert stopped == [True]


@pytest.mark.parametrize("chosen", ["", "ollama:x"])
def test_a_first_model_is_tried_out_for_a_moment_only(gateway, monkeypatch, chosen):
    # With no other model the first message waits for this one. A big one was read from the disk to
    # its end to try it out, then thrown out of memory, and then loaded again for the message.
    from cagentic import gateway as gateway_module

    name, clock, stopped = "hf.co/a/b:Q4_K_M", SimpleNamespace(now=1000.0), []
    client = _Downloaded(name)
    monkeypatch.setattr(model_hub._UntilNeeded, "LOOK_EVERY", 0.0)
    monkeypatch.setattr(model_hub._UntilNeeded, "_clock", lambda _self: clock.now)
    monkeypatch.setattr(gateway_module, "_build_client", lambda *_a: client)
    monkeypatch.setattr(gateway_module.ollama_support, "why_not", lambda *_a: "")
    monkeypatch.setattr(gateway, "memory_status", lambda: {"models": []})
    monkeypatch.setattr(gateway, "_model_spec", chosen)

    def load_check(_model, cancel):
        for seconds in (5, 60):
            clock.now += seconds
            stopped.append(cancel.is_set())
        return None

    client.load_check = load_check
    assert gateway.pulls._load_check(name, threading.Event()) is None
    assert stopped == [False, not chosen]


def test_a_download_ollama_could_not_run_before_is_asked_about_first(gateway, monkeypatch):
    # Hours of downloading, "Ollama can't run it", Delete, and a week later the same again.
    from cagentic import gateway as gateway_module
    from cagentic.ollama_client import CANT_RUN

    name = "hf.co/a/b:Q4_K_M"
    client = _Downloaded(name)
    monkeypatch.setattr(gateway_module, "_build_client", lambda *_a: client)
    monkeypatch.setattr(gateway_module.ollama_support, "can_run", lambda *_a, **_k: True)
    monkeypatch.setattr(model_hub, "architecture", lambda _name: "llama")
    monkeypatch.setattr(gateway, "memory_status", lambda: {"models": []})
    client.load_check = lambda *_a: f"{CANT_RUN}: it can't read this file."
    assert "can't read" in gateway.pulls._load_check(name, threading.Event())

    gateway.start_pull(name)
    _until(lambda: gateway.list_pulls()[0]["state"] == "done")
    row = gateway.list_pulls()[0]
    assert row["status"] == "Already on this computer" and "can't read" in row["warning"]
    client.row["name"] = "another:1b"  # it was deleted since
    gateway.start_pull(name)
    _until(lambda: gateway.list_pulls()[0]["state"] == "error")
    row = gateway.list_pulls()[0]
    assert row["blocked"] and row["error"].startswith("Not downloaded. Ollama can't run this")


def test_a_library_model_ollama_does_not_know_says_so_without_being_loaded(gateway, monkeypatch):
    from cagentic import gateway as gateway_module

    client = _Downloaded("dory9:7b", architecture="dory")
    monkeypatch.setattr(gateway_module, "_build_client", lambda *_a: client)
    monkeypatch.setattr(gateway_module.ollama_support, "why_not", lambda _c, kind: f"no {kind}")
    monkeypatch.setattr(gateway_module.ollama_support, "remember_failure", lambda *_a: None)
    assert gateway.pulls._load_check("dory9:7b", threading.Event()) == "no dory"
    assert client.loads == 0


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
        assert call("/api/models/hf/search?q=qwen&sort=likes") == (
            200,
            {"results": [], "left_out": 0, "asking": False},
        )
        assert call("/api/models/pull", {"model": "../../etc"})[0] == 400
        status, payload = call("/api/models/library?q=gemma")
        assert status == 200 and {"gemma3", "gemma4"} <= {m["name"] for m in payload["results"]}
    finally:
        gateway.stop()


def test_the_page_has_words_for_every_fit_and_for_no_other():
    # Two answers that nothing had given for a while still stood there with their explanations.
    code = Path(hardware.__file__)
    page = (code.parent / "gateway_assets" / "app.js").read_text(encoding="utf-8")
    table = page.split("const FIT={")[1].split("};")[0]
    given = re.findall(r'"fit": "(\w+)"', code.read_text(encoding="utf-8"))
    assert set(re.findall(r"(\w+):\[", table)) == set(given) - {"unknown"}  # which draws nothing


GLIMMER = [
    _found("meta-llama/Muse-Glimmer-1.5-30B-GGUF", "m-Q4_K_M.gguf", context=9, downloads=2500000),
    _found("unsloth/Muse-Glimmer-1.5-30B-GGUF", "m-Q4_K_M.gguf", context=9, downloads=900000),
    _found("magnitudedev/Muse-Glimmer-1.5-30B-Magnitude", "EQ3/m-EQ3.gguf", tags=["dflash"]),
    _found("magnitudedev/Qwen4-35B-A3B-Magnitude", "EQ3/q-EQ3.gguf"),
]


@pytest.mark.parametrize("words", ["muse glimmer", "glimmer 30b", ""])
def test_magnitudes_version_is_with_the_model_it_was_made_from(monkeypatch, words):
    # 1,600 downloads beside 2.5 million: Hugging Face's first hundred for "muse" didn't have it.
    _hugging_face(monkeypatch, *GLIMMER)
    found = model_hub._hf_get
    ours = model_hub.magnitude_builds.OWNER

    def few(path, params=None):
        rows = found(path, params)
        if path != "/models" or "author" in dict(params or []):
            return rows
        return [row for row in rows if not row["id"].startswith(ours)]

    monkeypatch.setattr(model_hub, "_hf_get", few)
    rows = model_hub.find(words, "downloads")["results"]
    assert len(rows) == 1  # one line for the model, and Qwen4 isn't what was asked for
    everybody = [rows[0], *rows[0]["variants"]]
    own = [row for row in everybody if row["for_magnitude"]]
    assert [row["name"] for row in own] == ["Muse-Glimmer-1.5-30B-Magnitude"] and own[0]["helper"]


def test_magnitude_can_be_searched_for_by_name(monkeypatch):
    _hugging_face(monkeypatch, *GLIMMER)
    rows = model_hub.find("magnitudedev", "downloads")["results"]
    assert {row["author"] for row in rows} == {"magnitudedev"} and len(rows) == 2


def test_a_search_works_when_magnitudes_versions_cannot_be_asked_for(monkeypatch):
    _hugging_face(monkeypatch, *GLIMMER[:2])
    found = model_hub._hf_get

    def busy(path, params=None):
        if "author" in dict(params or []):
            raise model_hub.HubError("Hugging Face is busy.")
        return found(path, params)

    monkeypatch.setattr(model_hub, "_hf_get", busy)
    assert model_hub.find("glimmer", "downloads")["results"]


def test_a_model_whose_part_that_sees_is_only_among_its_files_sees_pictures() -> None:
    files = ("SmolVLM-500M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf")
    assert model_hub._repo_summary(_found("ggml-org/SmolVLM-GGUF", *files))["vision"]
    assert not model_hub._repo_summary(_found("a/Qwen3-GGUF", files[0]))["vision"]
    hears = _found("ggml-org/ultravox-GGUF", *files, purpose="audio-text-to-text")
    assert not model_hub._repo_summary(hears)["vision"]
