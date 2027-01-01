"""Choosing, loading and talking to a model makes sense at every step.

Mete, Dec 25 2026: "just make things MAKE SENSE … its like the app is unusable, not because of
anything big, but because of the 20 bugs and annoyances you encounter when just trying to use a
model". Walking the app turned up about 75 of them. This file holds the ones about using a model;
the page's own functions run in Node, so what is tested is what the window shows.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cagentic import model_names
from cagentic.engine import QueryEngine, normalize_messages_for_api
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient
from cagentic.state import AppState

ASSETS = Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets"
JS = (ASSETS / "app.js").read_text(encoding="utf-8")
CSS = (ASSETS / "app.css").read_text(encoding="utf-8")
HTML = (ASSETS / "index.html").read_text(encoding="utf-8")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page")

# The page is one script, so a test takes the functions it needs out of it by name.
_HARNESS = r"""
const [src, names, before, expr] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const lines = src.split('\n');
const even = text => (text.match(/[([{]/g) || []).length === (text.match(/[)\]}]/g) || []).length;
const cut = name => {
  const at = lines.findIndex(l => l.replace(/^async /, '').startsWith('function ' + name + '(') || l.startsWith('const ' + name + '='));
  if (at < 0) throw new Error('not in app.js: ' + name);
  let end = at;
  if (/^(async )?function/.test(lines[at])) { if (!even(lines[at])) while (lines[++end] !== '}'); }
  else while (!even(lines.slice(at, end + 1).join('\n'))) end++;
  return lines.slice(at, end + 1).join('\n');
};
const run = new Function(before + '\n' + names.map(cut).join('\n') + '\nreturn (' + expr + ');');
Promise.resolve(run()).then(v => process.stdout.write(JSON.stringify(v)));
"""


def page(expr: str, *names: str, before: str = ""):
    """The value of *expr* with the named functions of app.js around it."""
    # Downloads: a name has to differ from theirs too. And what is being deleted.
    before = "const mb={pulls:[],deleting:new Set()};" + before
    done = subprocess.run(
        ["node", "-e", _HARNESS],
        input=json.dumps([JS, list(names), before, expr]),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


_NAMING = (
    "isBig",
    "_MODEL_WORDS",
    "_MODEL_SPACED",
    "_MODEL_BUILD",
    "_modelWord",
    "_modelWords",
    "_modelParts",
    "modelParts",
    "_knownModels",
    "_titled",
    "_sameTitle",
    "modelTitle",
    "mbKey",
)


def titles(*specs: str, installed: tuple[str, ...] = ()) -> list[str]:
    known = (
        f"const state={{settings:{{models:{json.dumps(list(installed))}}}}}, mm={{catalog:null}};"
    )
    return page(f"{json.dumps(list(specs))}.map(modelTitle)", *_NAMING, before=known)


@needs_node
def test_a_model_has_one_readable_name() -> None:
    """It went by "unsloth/Qwen4-35B-A3…", "Qwen4-35B-A3B", the whole path and "qwen4:35b-a3b",
    depending on the screen."""
    names = {
        "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M": "Qwen4 35B A3B",
        "qwen4:35b-a3b": "Qwen4 35B A3B",
        "ollama:qwen4:35b-a3b": "Qwen4 35B A3B",
        "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf": "Qwen4 35B A3B",
        "hf.co/bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M": "Qwen3 0.6B",
        "hf.co/bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M": "Gemma 3 12B",
        "gemma3:12b": "Gemma 3 12B",
        "gemma3n:e4b": "Gemma 3n E4B",
        "llama3.2:latest": "Llama 3.2",
        "llama3.1:8b-instruct-q4_K_M": "Llama 3.1 8B Instruct",
        "mistral-small3.2:24b": "Mistral Small 3.2 24B",
        "mixtral:8x7b": "Mixtral 8x7B",
        "gpt-oss:20b": "GPT-OSS 20B",
        "deepseek-r1:8b": "DeepSeek R1 8B",
        "qwen3-vl:8b": "Qwen3 VL 8B",
        "lfm2.5:8b": "LFM2.5 8B",
        "smollm3:3b": "SmolLM3 3B",
        "glm4:9b": "GLM 4 9B",
        "glm-4.7-flash": "GLM 4.7 Flash",
        "olmo3:7b": "OLMo 3 7B",
        "magnitude:local:My model:ab12": "My model",
        "anthropic:claude-haiku-4-5-20251001": "Claude Haiku 4.5",
        "anthropic:claude-3-5-sonnet-latest": "Claude 3.5 Sonnet",
        "anthropic:claude-opus-5-6": "Claude Opus 5.6",
        "openai:gpt-4o-mini": "GPT-4o mini",
        "openai:gpt-4.1-nano-2025-04-14": "GPT-4.1 nano",
        "openai:gpt-6.2-sol": "GPT-6.2 Sol",
        "openai:o3": "o3",
        "": "",
    }
    assert dict(zip(names, titles(*names))) == names


@needs_node
def test_two_builds_of_one_model_can_be_told_apart() -> None:
    q4 = "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
    q6 = "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K"
    other = "hf.co/bartowski/Qwen4-35B-A3B-GGUF:Q4_K_M"
    assert titles(q4, installed=(q4, "gemma3:12b")) == ["Qwen4 35B A3B"]
    assert titles(q4, q6, installed=(q4, q6)) == ["Qwen4 35B A3B (Q4_K_M)", "Qwen4 35B A3B (Q6_K)"]
    assert titles(q4, other, installed=(q4, other)) == [
        "Qwen4 35B A3B (Q4_K_M, unsloth)",
        "Qwen4 35B A3B (Q4_K_M, bartowski)",
    ]
    # Two rows of the menu read the same, letter for letter.
    assert titles("qwen3:8b", "qwen3-8b:latest", installed=("qwen3:8b", "qwen3-8b:latest")) == [
        "Qwen3 8B (qwen3:8b)",
        "Qwen3 8B (qwen3-8b)",
    ]
    # One model in both engines was told apart by "(Qwen4-35B-A3B-UD-Q4_K_M.gguf)", or not at all.
    big = "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf"
    for ours in (q4, "qwen4:35b-a3b"):
        both = ["Qwen4 35B A3B (Ollama)", "Qwen4 35B A3B (Magnitude)"]
        assert titles(ours, big, installed=(ours, big)) == both
    assert titles(q4, q6, big, installed=(q4, q6, big)) == [
        "Qwen4 35B A3B (Q4_K_M, Ollama)",
        "Qwen4 35B A3B (Q6_K)",
        "Qwen4 35B A3B (Magnitude)",
    ]


_BOLT = (
    "magnitude:hf:nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/"
    "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
)
# As the two engines, Hugging Face, OpenAI, Anthropic and the services in their place spell names.
_SPELLINGS = [
    *(_BOLT, "hf.co/x/Foo-30B-A3B-24GB-Q4_K_M-GGUF:Q4_K_M", "foo:7b-16gb", "24gb", "me/x-8GB"),
    *("qwen4:35b-a3b", "ollama:qwen4:35b-a3b", "llama3.2", "llama3.2:latest", "gemma4:e4b-it-qat"),
    *("llama3.1:8b-instruct-q4_K_M", "llama3.2:3b-text-fp16", "mixtral:8x7b", "command-r7b"),
    *("phi4-mini-reasoning:3.8b", "deepseek-coder-v2:16b", "gpt-oss:120b-cloud", "me/my-model:v2"),
    *(
        "registry.ollama.ai/library/qwen3:8b",
        "localhost:5000/me/qwen3:8b",
        "rnj-1:8b",
        "constructor:7b",
    ),
    *("hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS"),
    *("hf.co/x/Some_Model-1.5B-GGUF:IQ4_XS", "hf.co/x/model-BF16-GGUF:BF16", "hf.co/x/y:MXFP4_MOE"),
    *("huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF:Q8_0", "hf.co/odd", "hf.co/a/b/c:Q4_0"),
    *("hf.co/bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M", "hf.co/mradermacher/Foo-7B-i1-GGUF:i1-Q4_K_M"),
    *(
        "hf.co/Triangle104/Foo-7B-Instruct-Q4_K_M-GGUF",
        "hf.co/Triangle104/Foo-7B-Q5_K_M-GGUF:Q5_K_M",
    ),
    "hf.co/DavidAU/Llama-3.2-8X3B-MOE-Dark-Champion-Instruct-uncensored-abliterated-18.4B-GGUF:Q8_0",
    "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf",
    "magnitude:hf:unsloth/GLM-5-GGUF/UD-Q2_K_XL/GLM-5-UD-Q2_K_XL-00001-of-00007.gguf",
    *("magnitude:hf:a/b", "magnitude:local:My model:ab12", "magnitude:local:qwen3-8b-q4_0:ab12"),
    *("anthropic:claude-haiku-4-5-20251001", "anthropic:claude-3-5-sonnet-latest", "openai:o3"),
    *("openai:gpt-4.1-nano-2025-04-14", "openai:chatgpt-4o-latest", "openai:gpt-5.5-codex-mini"),
    *("openai:qwen/qwen3-8b", "openai:anthropic/claude-opus-4.6", "openai:qwen3-8b@q4_k_m"),
    *("openai:/models/qwen3 8b.gguf", "openai:C:\\models\\qwen3-8b-q4_k_m.gguf", "openai:/a/"),
    *(
        "\u0646\u0645\u0648\u0630\u062c-\u0639\u0631\u0628\u064a:7b",
        "\u6a21\u578b-7b",
        "\u00fcber-\u00e4hnlich:7b",
    ),
    *("---", "a__b", "7b", "Q4_K_M", "it", "latest", "openai:", "magnitude:", "hf.co/", " ", ""),
]


@needs_node
def test_the_page_and_the_gateway_call_a_model_the_same() -> None:
    """ "Loading SmolLM2-135M-Instruct was cancelled, so there is no answer." stood under a header
    that says "SmolLM2 135M Instruct": the page and Python each had a way to name a model."""
    # Alone, with the others beside them, and with another build of the same one.
    builds = [f"{s}-q8_0" for s in _SPELLINGS if s and not s.startswith("magnitude:")]
    for known in ([], _SPELLINGS, builds):
        ours = [model_names.title(spec, known) for spec in _SPELLINGS]
        theirs = titles(*_SPELLINGS, installed=tuple(known))
        assert dict(zip(_SPELLINGS, ours)) == dict(zip(_SPELLINGS, theirs))
    who = page(
        f"{json.dumps(_SPELLINGS)}.map(s=>[modelParts(s).owner, modelParts(s).build])", *_NAMING
    )
    assert [[p.owner, p.build] for p in map(model_names.parts, _SPELLINGS)] == who


@needs_node
def test_a_name_is_read_right_however_it_is_put_together() -> None:
    """ "Foo 7B Instruct Q4 K M" for a repository made by Hugging Face's own converter, "Qwen3
    8b@q4 K M" for one of LM Studio's, and "function Object() { [native code] } 7B"."""
    names = {
        "hf.co/Triangle104/Foo-7B-Instruct-Q4_K_M-GGUF:Q4_K_M": "Foo 7B Instruct",
        "hf.co/x/Foo-7B-IQ4_XS-GGUF": "Foo 7B",
        "openai:qwen3-8b@q4_k_m": "Qwen3 8B",
        "constructor:7b": "Constructor 7B",
        "lfm2.5:8b": "LFM2.5 8B",  # as Hugging Face's copy of it reads
        "gemma4:12b-it-qat": "Gemma 4 12B QAT",
        # "24GB" is the graphics card it was made to fit. The heading said it above "About 22 GB",
        # so the model had two sizes.
        _BOLT: "NVIDIA Nemotron 3.5 Bolt 74B A9B",
        "hf.co/x/Foo-30B-A3B-24GB-Q4_K_M-GGUF:Q4_K_M": "Foo 30B A3B",
    }
    assert dict(zip(names, titles(*names))) == names
    # Where it is all that tells two files apart it is said, as any other build.
    bigger = _BOLT.replace("24GB", "32GB")
    assert titles(_BOLT, installed=(_BOLT, bigger)) == ["NVIDIA Nemotron 3.5 Bolt 74B A9B (24GB)"]


@needs_node
def test_a_model_has_one_size() -> None:
    """21.6 GB in the menu was 20.1 GB in the Models window: one divided by 1000s, one by 1024s."""
    sizes = [0, 900, 484e6, 1.9e9, 21.6e9, 36e9, 226e9]
    assert page(f"{json.dumps(sizes)}.map(fmtSize)", "fmtSize") == [
        "",
        "1 KB",
        "484 MB",
        "1.9 GB",
        "21.6 GB",
        "36 GB",
        "226 GB",
    ]
    assert "function mbBytes" not in JS and "function mmSize" not in JS


@needs_node
def test_the_line_under_a_name_helps_to_choose() -> None:
    """ "bartowski" stood under nearly every one. The name says it where two would read the same."""
    models = [
        {"spec": "a", "size": 7.3e9, "fit": "good", "owner": "bartowski", "sees": True},
        {"spec": "b", "size": 226e9, "fit": "no", "owner": "unsloth"},
        {"spec": "c", "remote": True, "sees": True},
        {"spec": "magnitude:d", "size": 36e9, "fit": "good"},
        {"spec": "magnitude:e", "size": 105e9, "fit": "slow"},
        {"spec": "magnitude:f", "size": 105e9, "fit": "unknown"},
        {"spec": "magnitude:g", "size": 900e9, "fit": "no"},
    ]
    names = ("modelFacts", "fitWords", "fitName", "isBig", "fmtSize", "FIT", "mbKey")
    known = "const mm={sees:false,why:''};"
    assert page(f"{json.dumps(models)}.map(modelFacts)", *names, before=known) == [
        "7.3 GB · Runs well · Sees pictures",
        "226 GB · Too big for this computer",
        "",
        "36 GB · Runs well with Magnitude",
        "105 GB · Runs slowly with Magnitude",
        "105 GB · Uses Magnitude",
        "900 GB · Too big for this computer",
    ]


# ------------------------------------------------------------ how fast it was --


class _Chunks(OllamaClient):
    """An Ollama that needed 22 s to load, 3 s to read and 2.9 s to write 82 tokens."""

    def chat_stream(self, *_args, **_kwargs):
        yield {"message": {"role": "assistant", "content": "Hi "}}
        yield {
            "message": {"role": "assistant", "content": "there."},
            "done": True,
            "eval_count": 82,
            "prompt_eval_count": 7300,
            "total_duration": 27_900_000_000,
            "load_duration": 22_000_000_000,
            "eval_duration": 2_900_000_000,
        }

    def model_limits(self, _model):
        return {}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path


def _answered(home) -> tuple[QueryEngine, dict]:
    state = AppState(workspace=home, home=home)
    state.update(active_model_spec="hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
    engine = QueryEngine(client=_Chunks("http://unused"), model="qwen4", state=state)
    done = [e for e in engine.submit_message("hello") if e.kind == "done"][0]
    return engine, done.data["stats"]


def test_the_speed_leaves_out_loading_and_reading(home) -> None:
    """The first reply of a 28 tokens/s model said "3 tok/s": it divided by the whole wait."""
    _engine, stats = _answered(home)
    assert stats["output"] == 82
    assert stats["write_ms"] == 2900 and stats["load_ms"] == 22_000
    assert stats["model"] == "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"


def test_the_line_under_a_reply_is_still_there_when_the_chat_is_opened_again(home) -> None:
    engine, stats = _answered(home)
    shown = Gateway.render_messages(object(), engine.messages)  # type: ignore[arg-type]
    assert shown[-1]["stats"] == stats
    # It is about the reply, not part of what the model reads next.
    assert all("stats" not in m for m in normalize_messages_for_api(engine.messages))


_STATS = r"""
const UI_LANG='en';
const document={createElement:()=>({})}, esc=x=>x, state={settings:{models:[]}}, mm={catalog:null};
"""


@needs_node
def test_the_line_under_a_reply_says_who_wrote_it_and_how_fast() -> None:
    def line(**stats) -> dict:
        got = page(
            f"statsRow({json.dumps(stats)})",
            *_NAMING,
            "fmtSeconds",
            "fmtCost",
            "statsRow",
            before=_STATS,
        )
        return got and {
            "text": got["innerHTML"].replace('<span class="ds-sep">·</span>', " · "),
            "tip": got["title"],
        }

    local = line(
        model="gemma3:12b",
        input=7300,
        output=82,
        write_ms=2900,
        load_ms=22_000,
        seconds=5.8,
        cost={"spent": None, "saved": 0},
    )
    assert local["text"] == "Gemma 3 12B · 28 tokens/s · 6s"
    assert "Loading the model took 22s" in local["tip"] and "gemma3:12b" in local["tip"]
    # A local model is not "$0.00", and a two-word answer has no speed worth showing.
    assert "$" not in line(model="gemma3:12b", output=3, write_ms=100, cost={"spent": 0})["text"]
    assert line(model="gemma3:12b", output=3, write_ms=100)["text"] == "Gemma 3 12B"
    assert "$" in line(model="anthropic:claude-opus-5-6", cost={"spent": 0.02, "saved": 0})["text"]


# ------------------------------------------------------- waiting for the model --


@needs_node
def test_two_hundred_models_are_named_without_reading_forty_thousand_names() -> None:
    """Every title is compared with that of every other model, and the names were taken apart anew each
    time: with 200 models each letter typed into the list of installed ones stood still for 0.2 s, and
    for a second on a slow computer."""
    specs = [f"hf.co/someone/Model-{n}B-GGUF:Q4_K_M" for n in range(200)]
    before = f"const state={{settings:{{models:{json.dumps(specs)}}}}}, mm={{catalog:null}};"
    count = """(() => { let read=0, asked=0; const lower=String.prototype.toLowerCase, get=Map.prototype.get;
      String.prototype.toLowerCase=function(){ read++; return lower.call(this); };
      Map.prototype.get=function(k){ asked++; return get.call(this,k); };
      const names=state.settings.models.map(modelTitle);
      String.prototype.toLowerCase=lower; Map.prototype.get=get; return [names[7], read, asked]; })()"""
    name, read, asked = page(count, *_NAMING, before=before)
    assert name == "Model 7B"
    assert read < 20 * len(specs)
    assert asked < 20 * len(specs)  # nor is each one held against all the others


@needs_node
def test_a_model_that_comes_later_is_told_apart_from_its_twin() -> None:
    # What shares a title is worked out once per list, so a new list has to be noticed.
    here, there = (f"hf.co/a/Foo-7B-GGUF:{build}" for build in ("Q4_K_M", "Q8_0"))
    before = f"const state={{settings:{{models:[{json.dumps(here)}]}}}}, mm={{catalog:null}};"
    ask = f"modelTitle({json.dumps(here)})"
    more = f"[{ask},(mb.pulls=[{{model:{json.dumps(there)}}}],{ask}),(mb.pulls=[],{ask})]"
    assert page(more, *_NAMING, before=before) == ["Foo 7B", "Foo 7B (Q4_K_M)", "Foo 7B"]


_WAIT = r"""
const state={settings:{models:[]}}, mm={catalog:null}, live={thinking:null};
const wait={phase:'loading',spec:'gemma3:12b',since:0,again:false};
const LOAD_TIMES_KEY='k', localStorage={getItem:()=>SAVED,setItem(){}};
const getThread=()=>({querySelectorAll:()=>({length:1})});
"""
_WAITING = (*_NAMING, "loadTimes", "usualLoadTime", "loadWaits", "loadStep", "waitLabel")
_WAITING += ("isBig", "firstLoad", "waitHint", "loadsInLine")


@needs_node
def test_a_model_that_is_loading_is_not_called_thinking() -> None:
    """ "Thinking 51s" was 48 s of reading a file from the disk."""

    def at(phase: str, seconds: int, times: str = "{}", again: bool = False) -> list[str]:
        setup = _WAIT.replace("SAVED", json.dumps(times))
        return page(
            f"(wait.phase={json.dumps(phase)}, wait.again={json.dumps(again)}, [waitLabel(), waitHint({seconds})])",
            *_WAITING,
            before=setup,
        )

    assert at("loading", 1) == ["Loading Gemma 3 12B into memory", ""]
    # One name for one model: the header told two builds apart, and this line didn't.
    qwen = "hf.co/unsloth/Qwen3-8B-GGUF:"
    twins = _WAIT.replace("SAVED", "'{}'").replace("gemma3:12b", qwen + "Q4_K_M")
    twins = twins.replace("models:[]", f"models:['{qwen}Q4_K_M','{qwen}Q8_0']")
    said = page("waitLabel()", *_WAITING, before=twins)
    assert said == "Loading Qwen3 8B (Q4_K_M) into memory"
    assert at("loading", 5)[1] == "The next messages won’t wait for this."
    assert at("loading", 70)[1] == "Large models can take a few minutes."
    assert at("reading", 2) == ["Reading your message", ""]
    # After a step it goes on thinking, also while it reads what came back: one word, one clock.
    assert at("reading", 2, again=True)[0] == "Thinking"
    assert at("thinking", 2)[0] == "Thinking"


@needs_node
def test_the_line_keeps_the_model_while_its_engine_starts_and_room_is_made() -> None:
    """Within thirteen seconds one message read "Loading LFM2.5", "Starting Magnitude", "Making room in
    memory", "Starting Magnitude" and "Loading LFM2.5 into memory", in the chat and in the header.
    Somebody had chosen a model, and no Magnitude."""
    big = "magnitude:hf:LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-Q4_K_M.gguf"
    for spec, name, engine in (
        (big, "LFM2.5 350M", "Magnitude"),
        ("gemma3:12b", "Gemma 3 12B", "Ollama"),
    ):
        setup = _WAIT.replace("SAVED", json.dumps(json.dumps({spec.lower(): 9}))).replace(
            "gemma3:12b", spec
        )
        steps = """['engine','room',''].map(why=>{ wait.waitsFor=why;
            return [waitLabel(), waitHint(2), waitHint(5), memDetail({name:wait.spec,state:'loading',waits_for:why})]; })"""
        names = (*_WAITING, "memStays", "memSlow", "memDetail")
        line, menu = f"Loading {name} into memory", "Loading into memory…"
        assert page(steps, *names, before=setup + "const mem={unified:false,rows:new Map()};") == [
            [line, "", f"{engine}, which runs this model, is starting.", menu],
            [line, "", "Making room in memory first.", menu],
            [line, "", "The next messages won’t wait for this.", menu],
        ]


@needs_node
def test_the_first_load_of_a_big_model_says_that_it_takes_minutes() -> None:
    """The menu said so at every load, also at the tenth, and the chat, where somebody was waiting,
    never: a model of 229 MB stood there as "Loading" for four minutes."""
    model = "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf"
    names = (*_WAITING, "memStays", "memSlow", "memDetail")

    def said(times: dict) -> list[str]:
        setup = _WAIT.replace("SAVED", json.dumps(json.dumps(times)))
        setup = setup.replace("gemma3:12b", model) + "const mem={unified:false};"
        row = json.dumps({"name": model, "state": "loading", "waits_for": ""})
        return page(f"[waitHint(5), waitHint(70), memDetail({row})]", *names, before=setup)

    # Why, too: under a model of 229 MB the minutes alone looked like a mistake.
    first = "The first time can take a few minutes"
    why = f"{first}: Magnitude tries out what runs fastest here."
    assert said({}) == [why, why, f"Loading. {first}."]
    later = "The next messages won’t wait for this."
    assert said({model.lower(): 40}) == [later, later, "Loading into memory…"]


@needs_node
def test_the_usual_time_is_that_of_loads_that_ended() -> None:
    """ "Loading 2s of about 3s" stood over two minutes of loading, because somebody had once pressed
    Stop after 3; and a model chosen in the middle of a wait began with the seconds of the first."""
    setup = r"""
    const kept={}, wait={phase:'loading',spec:'gemma3:12b',since:Date.now()-5000,again:false};
    const clock=()=>Date.now();
    const LOAD_TIMES_KEY='k', localStorage={getItem:()=>kept.k||'{}',setItem:(k,v)=>{ kept.k=v; }};
    const live={thinking:{}}, mbKey=n=>n, paintWait=()=>{}, paintModelState=()=>{}, memHeard=()=>{};
    const loadHeld=new Map(), loadWaited=new Map(), state={chats:[]};
    const memKey=mbKey, mm={catalog:{groups:[{models:[{spec:'gemma3:12b',size:8e9}]}]}};
    """
    names = ("loadTimes", "noteLoadTime", "setWaitPhase", "waitForModel", "noteHeld", "loadWaits")
    names += ("catalogRow", "loadsInLine")

    def learned(*steps: str) -> dict:
        said = f"({', '.join(steps)}, [loadTimes(), Math.round((Date.now()-wait.since)/1000)])"
        return page(said, *names, before=setup)

    ready = "waitForModel({model:'gemma3:12b',state:'ready'})"
    other = "waitForModel({model:'llama3.2:3b',state:'loading'})"
    assert learned("setWaitPhase('')")[0] == {}
    assert learned(ready)[0] == {"gemma3:12b": 5}
    assert learned(other) == [{}, 0]
    assert learned(other, other.replace("loading", "ready"))[0] == {}
    # What a load waited for before it began, such as the reply in another chat, is no part of it.
    begins = "(wait.waitsFor='reply', waitForModel({model:'gemma3:12b',state:'loading'}))"
    assert learned(begins, ready)[0] == {}
    # "(8 GB)" stands there before Ollama has been asked for it, or it came a second or two later.
    begins = "waitForModel({model:'gemma3:12b',state:'loading',size:0})"
    assert page(f"({begins}, wait.size)", *names, before=setup) == 8e9


@needs_node
def test_the_clock_of_a_load_begins_with_the_loading() -> None:
    """ "Waiting for the reply in “A lighthouse keeper” 2m 24s" went on as "Loading LFM2.5 350M into memory
    2m 25s" in the first second of loading it."""
    setup = r"""
    const now=Date.now(), state={chats:[],busy:false}, live={thinking:{}};
    const wait={phase:'loading',spec:'gemma3:12b',since:now-145000,waitsFor:'reply',size:0};
    const mem={rows:new Map([['gemma3:12b',{name:'gemma3:12b',state:'loading',waits_for:'reply'}]]),
      also:new Map(),since:new Map([['gemma3:12b',now-146000]])};
    const mbKey=n=>n, plainTitle=t=>t, modelTitle=n=>n, clock=()=>Date.now();
    const setWaitPhase=()=>{}, paintWait=()=>{}, paintModelState=()=>{}, memHeard=()=>{};
    const mm={catalog:null}, loadHeld=new Map(), loadWaited=new Map(), secs=()=>Math.round((Date.now()-loadSince('gemma3:12b'))/1000);
    const told=why=>{ mem.rows.get('gemma3:12b').waits_for=why; waitForModel({model:'gemma3:12b',state:'loading',waits_for:why}); return secs(); };
    """
    names = (
        "isBig",
        "memKey",
        "memRow",
        "memSince",
        "loadHeldBy",
        "loadSince",
        "loadWaits",
        "noteHeld",
        "waitForModel",
        "loadsInLine",
        "catalogRow",
    )
    # Its own steps, such as starting the engine, are part of the loading.
    assert page("[secs(), told('reply'), told('engine'), told('')]", *names, before=setup) == [
        146,
        146,
        0,
        0,
    ]
    before = setup.replace("waitsFor:'reply'", "waitsFor:''").replace(
        "waits_for:'reply'", "waits_for:''"
    )
    assert page("[secs(), told('engine'), told('')]", *names, before=before) == [146, 146, 146]


@needs_node
def test_a_message_whose_model_is_loaded_beside_the_other_reply_says_so() -> None:
    """The header said "Loading 9s" and the chat under it "Waiting for the reply in \u201cA lighthouse\u201d
    9s", with "Models on this computer answer one chat after the other." There was room for both models:
    it was answered as soon as its own one was loaded, while the other reply went on."""
    setup = _WAIT.replace("SAVED", "'{}'").replace(
        "wait={phase:'loading',spec:'gemma3:12b',since:0,again:false}",
        "wait={phase:'line',spec:'gemma3:12b',since:Date.now(),waitsFor:'reply',size:8e9,chat:{id:'a',title:'A lighthouse'}}",
    )
    setup += """state.chats=[]; live.thinking={}; const loadHeld=new Map(), loadWaited=new Map();
    const mem={rows:new Map(),also:new Map(),since:new Map()}, clock=()=>Date.now();
    const setWaitPhase=()=>{}, paintWait=()=>{}, paintModelState=()=>{}, memHeard=()=>{}, plainTitle=t=>t;
    const row=(state,waits_for)=>{ mem.rows=new Map([['gemma3:12b',{name:'gemma3:12b',state,waits_for}]]); };
    """
    more = ("memKey", "memRow", "noteHeld", "waitForModel", "fmtSize", "catalogRow")
    names = tuple(dict.fromkeys((*_WAITING, *more)))
    says = "[waitLabel(), waitHint(9)]"
    theirs = [
        "Waiting for the reply in \u201cA lighthouse\u201d",
        "Models on this computer answer one chat after the other.",
    ]
    loading = ["Loading Gemma 3 12B into memory (8 GB)", "The next messages won’t wait for this."]
    assert page(says, *names, before=setup) == theirs
    assert page(f"(row('loading',''), {says})", *names, before=setup) == loading
    # No room for both: then the load waits for that reply, too.
    assert page(f"(row('loading','reply'), {says})", *names, before=setup) == theirs
    assert page(f"(row('loaded',''), {says})", *names, before=setup) == theirs
    # The other reply ends first: its clock goes on, as the loading had begun before that.
    ends = "waitForModel({model:'gemma3:12b',state:'ready'}), loadWaited.size"
    assert page(f"(row('loading',''), {ends})", *names, before=setup) == 0
    assert page(f"(row('loading','reply'), {ends})", *names, before=setup) == 1


_STATE = r"""
const state={settings:{model:'gemma3:12b',models:[]},connection:'online'};
const mm={catalog:{groups:[{models:MODELS}]}}, wait={phase:'',spec:'',since:0};
const mem={known:true,available:OLLAMA,big:false,rows:new Map(ROWS),also:new Map(),since:new Map()};
mb.pulls=PULLS; mb.settling=new Set();
"""
_STATES = (
    *_NAMING,
    "fmtSeconds",
    "memKey",
    "memRow",
    "memSince",
    "loadHeld",
    "loadHeldBy",
    "loadSince",
    "isBig",
    "memCan",
    "catalogRow",
    "isCloudModel",
    "ollamaSilent",
    "modelState",
    "providerOf",
    "providerName",
    "atHome",
    "loadWaits",
    "loadStep",
    "isFirstPull",
    "firstPull",
    "comingModel",
    "mbPercent",
    "describeModel",
)


@needs_node
def test_the_dot_beside_the_model_is_about_the_model() -> None:
    """It was green for a model that wasn't loaded, one that was deleted, and with Ollama stopped:
    it only said that the page had reached Cagentic."""

    def look(spec: str, rows=(), models=(), ollama: bool = True, pulls=()) -> tuple[str, str]:
        setup = (
            _STATE.replace("MODELS", json.dumps(list(models)))
            .replace("PULLS", json.dumps(list(pulls)))
            .replace("model:'gemma3:12b'", f"model:{json.dumps(spec)}")
            .replace("ROWS", json.dumps([[r["name"], r] for r in rows]))
            .replace("OLLAMA", json.dumps(ollama))
        )
        got = page(f"describeModel({json.dumps(spec)})", *_STATES, before=setup)
        return got["dot"], got["text"]

    gemma = "gemma3:12b"
    assert look(gemma) == ("idle", "")
    assert look(gemma, rows=[{"name": gemma, "state": "loaded"}]) == ("ready", "")
    assert look(gemma, rows=[{"name": gemma, "state": "loading"}]) == ("busy", "Loading…")
    for step in ("engine", "room"):  # of the loading itself
        steps = [{"name": gemma, "state": "loading", "waits_for": step}]
        assert look(gemma, rows=steps) == ("busy", "Loading…")
    assert look(gemma, ollama=False) == ("bad", "Ollama is off")
    assert look(gemma, models=[{"spec": gemma, "missing": True}]) == ("bad", "Not installed")
    assert look("anthropic:claude-opus-5-6") == ("", "Cloud")
    assert look("") == ("", "")
    # The first one, on its way: it is taken as soon as it is here.
    first = {"model": gemma, "state": "running", "total": 0, "completed": 0}
    assert look("", pulls=[first]) == ("busy", "Downloading…")
    assert look("", pulls=[{**first, "total": 9, "completed": 3}]) == ("busy", "Downloading 33%")
    assert look("", pulls=[{**first, "total": 9, "waiting": True}]) == ("busy", "Waiting")
    assert look("", pulls=[{**first, "state": "error"}]) == ("", "")


@needs_node
def test_the_clock_of_a_load_starts_when_the_load_does() -> None:
    """ "Loading Gemma 3 12B into memory 1m 21s", and for a minute of that it had waited until the
    reply in another chat was done. It looked like a load that takes four times as long as usual."""
    gemma = "gemma3:12b"

    def header(row: dict, *, waiting: str = "null") -> str:
        setup = _STATE.replace("MODELS", "[]").replace("PULLS", "[]").replace("OLLAMA", "true")
        setup = setup.replace("ROWS", json.dumps([[gemma, {"name": gemma, **row}]]))
        clocks = (
            f"mem.since.set('{gemma}',Date.now()-81000), loadWaited.set('{gemma}',Date.now()-21000)"
        )
        return page(
            f"(state.chats=[], {clocks}, Object.assign(wait,{waiting}), describeModel('{gemma}').text)",
            *_STATES,
            before=setup,
        )

    loading = {"state": "loading", "waits_for": ""}
    assert header(loading) == "Loading 21s"
    assert header({**loading, "waits_for": "reply"}) == "Waiting 1m 21s"  # all of it so far
    # The message that waits for the model hears of it before the list does, which is asked once a
    # second: the header said "Waiting 6s" above a chat that said "Loading".
    told = "{phase:'loading',spec:'gemma3:12b',told:true,waitsFor:'',since:Date.now()-81000}"
    assert header({**loading, "waits_for": "reply"}, waiting=told) == "Loading 21s"


def test_thinking_and_taking_a_model_have_one_name_each() -> None:
    """A model "Reasons first" on its page, was to "Think before answering" in Tuning, and was
    "Thinking" in the chat. And one button had four texts: Use, Use it, Use now, Start using it."""
    assert "thinking:'Thinks first'" in JS and '<label for="tn-think">Thinking</label>' in HTML
    for other in ("Reasons first", "Think before", "Use it'", "Use now", "Start using it"):
        assert other not in JS + HTML, other


def test_the_corner_only_speaks_up_when_something_is_wrong() -> None:
    states = JS[JS.index("function setConnectionState") : JS.index("function showBootState")]
    assert "online:{label:'',title:''}" in states
    assert ".gateway-status-dot.online { display: none; }" in CSS


# ------------------------------------------------------------ choosing a model --

_CHOOSE = r"""
const asked=[], said=[], input={value:TYPED,focus(){}};
const state={settings:{model:'gemma3:12b',models:[]},currentId:'a',bootReady:true,busy:BUSY};
const mm={catalog:null,changes:0,switching:false,others:[],wish:'',chosenAt:0}, wait={phase:'',spec:'',since:0};
const mem={known:true,available:true,big:false,rows:new Map(ROWS),also:new Map(),since:new Map()};
let _warmed='', _readFor='', _openingId='';
const shownChat=()=>({chat:state.currentId,empty:false});
const api=async(path,body)=>{ asked.push(path.split('/').pop()+' '+body.model); return {model:body.model,after_reply:LATER}; };
const memAct=async(path,body)=>{ asked.push(path.split('/').pop()+' '+body.model); };
const toast=text=>said.push(text), closeModelMenu=()=>{}, setModelBadge=()=>{}, refreshModelMenu=()=>{}, syncAttachNote=()=>{},
  refreshContextMeter=()=>{}, setConnectionState=()=>{}, tnOpen=()=>false;
"""


def _choosing(
    expr: str, *, typed: str = "", busy: bool = False, waits: bool = False, rows=()
) -> dict:
    setup = (
        _CHOOSE.replace("TYPED", json.dumps(typed))
        .replace("LATER", json.dumps(busy and not waits))
        .replace("BUSY", json.dumps(busy))
        .replace("ROWS", json.dumps([[r["name"], r] for r in rows]))
    )
    wrapped = f"(async()=>{{ {expr}; return {{asked,said}}; }})()"
    choosing = ("mbPull", "adoptModel", "choosing", "chooseModel", "takeModel", "switchModel")
    warming = ("loadModel", "warmModel", "readAhead")
    return page(wrapped, *_STATES, *warming, *choosing, before=setup)


@needs_node
def test_choosing_a_model_also_loads_it() -> None:
    """It took "Use", then "Load", and nothing said what the difference was."""
    chosen = _choosing("await switchModel('llama3.2:latest')")
    assert chosen["asked"] == ["model llama3.2:latest", "load llama3.2:latest"]
    # The header shows the name and "Loading"; a message on top of that says it twice.
    assert chosen["said"] == []
    # The one already chosen is only loaded, and one that is in memory is left alone.
    assert _choosing("await switchModel('gemma3:12b')")["asked"] == ["load gemma3:12b"]
    there = [{"name": "gemma3:12b", "state": "loaded"}]
    assert _choosing("await switchModel('gemma3:12b')", rows=there)["asked"] == []
    cloud = _choosing("await switchModel('anthropic:claude-opus-5-6')")
    assert cloud["asked"] == ["model anthropic:claude-opus-5-6"]


@needs_node
def test_changing_your_mind_stops_the_first_load() -> None:
    loading = [{"name": "gemma3:12b", "state": "loading"}]
    assert _choosing("await switchModel('llama3.2:latest')", rows=loading)["asked"] == [
        "model llama3.2:latest",
        "unload gemma3:12b",
        "load llama3.2:latest",
    ]


@needs_node
def test_choosing_a_model_during_a_reply_waits_for_the_next_message() -> None:
    chosen = _choosing("await switchModel('llama3.2:latest')", busy=True)
    assert chosen["asked"] == ["model llama3.2:latest"]
    assert chosen["said"] == ["Llama 3.2 will answer your next message"]
    # One that still waits for its model isn't a reply yet: this message is the one that gets it.
    waiting = _choosing("await switchModel('llama3.2:latest')", busy=True, waits=True)
    assert waiting["asked"] == ["model llama3.2:latest"] and waiting["said"] == []


@needs_node
def test_the_model_loads_while_the_message_is_written() -> None:
    assert _choosing("warmModel(); warmModel()", typed="What is")["asked"] == ["load gemma3:12b"]
    assert _choosing("warmModel()", typed="/mod")["asked"] == []
    assert _choosing("warmModel()", typed=" ")["asked"] == []
    assert _choosing("warmModel()", typed="hi", busy=True)["asked"] == []
    # One that is there reads what it will be sent, once for every message, chat and model.
    there = [{"name": "gemma3:12b", "state": "loaded"}]

    def asked(expr: str, **how) -> int:
        calls = _choosing(expr, typed="hi", rows=there, **how)["asked"]
        assert all(call.startswith("ahead") for call in calls)
        return len(calls)

    assert asked("warmModel(); warmModel()") == 1
    assert asked("warmModel(); state.currentId='b'; warmModel()") == 2
    assert asked("warmModel(); input.value=''; warmModel(); input.value='h'; warmModel()") == 2
    assert asked("warmModel()", busy=True) == 0


def test_the_menu_says_whether_a_model_suits_this_computer(home, monkeypatch) -> None:
    from cagentic import hardware, local_models, providers
    from cagentic.agent import Agent

    GB = 1024**3
    card = hardware.Hardware(64 * GB, "Card", 16 * GB, False)
    monkeypatch.setattr(hardware, "detect", lambda *a, **k: card)
    # 36 GB of which a small part is at work, by its name, by its family: "Runs slowly" in the
    # menu and "Runs well" everywhere else (Dec 2026).
    kinds = {
        "gemma3:12b": (8, "gemma3"),
        "qwen4:35b-a3b": (36, "qwen4moe"),
        "big:latest": (36, "gptoss"),
        "plain:70b": (36, "llama"),
        "huge:200b": (120, "llama"),
    }
    rows = [
        {"name": name, "size": size * GB, "details": {"family": family}}
        for name, (size, family) in kinds.items()
    ] + [{"name": "gpt-oss:120b-cloud", "size": 400, "remote_host": "https://ollama.com:443"}]
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: list(rows))
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    row = {"id": "hf:qwen/Qwen4-35B-A3B-GGUF/m.gguf", "name": "m", "quant": "Q8_0", "params": ""}
    big = local_models.facts({**row, "size": 36 * GB})
    listed = {**big, "modified": "", "unsupported": ""}
    monkeypatch.setattr(local_models, "installed", lambda *_a, **_k: [dict(listed)])
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "gemma3:12b", home)
    gateway = Gateway(agent, {"gateway": {"port": 19531}}, port=19531)
    menu = {m["spec"]: m for m in gateway.model_catalog()["groups"][0]["models"]}
    assert {spec: m["fit"] for spec, m in menu.items()} == {
        big["name"]: "good",
        "gemma3:12b": "good",
        "qwen4:35b-a3b": "good",
        "big:latest": "good",
        "plain:70b": "slow",
        "huge:200b": "no",
        "gpt-oss:120b-cloud": "",  # it runs on Ollama's servers
    }
    assert "only a small part of it works at a time" in menu["qwen4:35b-a3b"]["fit_note"]
    tab = {m["name"]: m for m in gateway.installed_models()["models"]}
    for spec, m in menu.items():
        same = ("fit", "fit_note", "size", "params", "quant", "source", "unsupported")
        assert {key: tab[spec][key] for key in same} == {key: m[key] for key in same}
    # Ollama on another computer: the memory of this one says nothing about it.
    gateway.config["host"] = "http://192.168.1.20:11434"
    elsewhere = gateway.model_catalog()["groups"][0]["models"]
    assert {m["fit"] for m in elsewhere if m["spec"] in kinds} == {"unknown"}


# ---------------------------------------------- writing while a reply is written --

_BOX = r"""
let _queue=[], _queueAt=null, _attachments=[];
const state={busy:true}, input={value:'',focus(){ keyboard=true; }}; let keyboard=false, inUse=()=>false;
const FIELDS='', document={}, _visibleDialog=()=>null, menuOpen=()=>false;
const $=id=>id==='#queueHead'?{textContent:''}:null, renderQueue=()=>{}, syncHint=()=>{}, saveDraft=()=>{}, autoGrow=()=>{};
const syncComposerState=()=>{}, dropDictation=()=>{};
const consumeAttachments=text=>({message:text,attachments:[]});
const restoreComposerDraft=(text,p)=>{ input.value=p.displayText; };
const type=text=>{ input.value=text; return queueMessage(); };
const waiting=()=>_queue.map(q=>q.message);
"""


def _box(expr: str):
    return page(
        f"(()=>{{ {expr} }})()",
        "fromComposer",
        "queueMessage",
        "newReplyId",
        "enqueue",
        "commandIn",
        "unqueue",
        before=_BOX,
    )


@needs_node
def test_several_messages_can_wait_for_a_reply() -> None:
    """The second message replaced the first without a word."""
    assert _box("type('one'); type('two'); type('  '); return [waiting(), input.value]") == [
        ["one", "two"],
        "  ",
    ]
    # They go out in the order they were written, one per finished reply.
    assert _box("type('one'); type('two'); return [unqueue(false).message, waiting()]") == [
        "one",
        ["two"],
    ]
    # A command acts on the chat as it is now, so it can't wait.
    assert _box("return [type('/clear'), waiting(), input.value]") == [False, [], "/clear"]


@needs_node
def test_a_waiting_message_is_never_lost() -> None:
    # After Stop the first one is back in the box, unless something is being written there.
    assert _box("type('one'); type('two'); unqueue(true); return [input.value, waiting()]") == [
        "one",
        ["two"],
    ]
    assert _box(
        "type('one'); input.value='half'; unqueue(true); return [input.value, waiting()]"
    ) == [
        "half",
        ["one"],
    ]
    # The keyboard comes along with it, unless something is being typed elsewhere.
    assert _box("type('one'); unqueue(true); return keyboard") is True
    assert _box("type('one'); inUse=()=>true; unqueue(true); return keyboard") is False


def test_the_message_box_grows_and_long_messages_fold() -> None:
    assert "window.innerHeight*.4" in JS and "max-height: max(130px, 40vh)" in CSS
    assert "foldLong(r)" in JS and ".user-message-text.folded" in CSS


def test_escape_in_a_menu_closes_the_menu_and_not_the_reply() -> None:
    header = JS[JS.index("$('#headerMenu').addEventListener('keydown'") :]
    escape = header[header.index("e.key==='Escape'") :][:120]
    assert "e.stopPropagation()" in escape


def test_the_first_screen_is_for_everybody_and_helps_without_a_model() -> None:
    quick = JS[JS.index("const QUICK=[") : JS.index("function showEmpty()")]
    assert "codebase" not in quick.split("const QUICK=[")[1]
    # tests/e2e/test_models_dialog.py downloads the first model from here in a real browser.
    assert "See other models" in quick and "Use ChatGPT or Claude" in quick
    assert "Choose a model first" in JS and "Write your first message" in JS


@needs_node
def test_a_download_says_how_far_how_fast_and_how_long() -> None:
    """It said "41%" and nothing else for half an hour."""

    def says(**row) -> str:
        so_far = {"status": "Downloading…", "completed": 7_800_000_000, "total": 22_800_000_000}
        call = f"mbProgress({json.dumps({**so_far, **row})})"
        return page(call, "fmtSize", "mbLeft", "mbProgress")

    assert says() == "7.8 of 22.8 GB"
    assert says(rate=90_000_000, eta=167) == "7.8 of 22.8 GB · 90 MB/s · about 3 min left"
    assert says(rate=2_500_000, eta=6000) == "7.8 of 22.8 GB · 3 MB/s · about 1 h 40 min left"
    # Not to the minute: "37 min" was "41 min" and "36 min" within the next few seconds.
    assert says(rate=6_800_000, eta=2210) == "7.8 of 22.8 GB · 7 MB/s · about 35 min left"
    assert says(rate=4_200_000, eta=3530) == "7.8 of 22.8 GB · 4 MB/s · about 1 h left"
    assert says(rate=90_000_000, eta=12) == "7.8 of 22.8 GB · 90 MB/s · less than a minute left"
    assert says(completed=560_000_000) == "560 MB of 22.8 GB"
    # No connection for a while: a speed and a time from before would be guesses.
    assert (
        says(stalled=True, rate=90_000_000, eta=167)
        == "7.8 of 22.8 GB · waiting for the connection"
    )
    assert says(status="Finishing up…") == "Finishing up…"


def _ending(
    error: Exception | dict,
    *,
    model: str = "gemma3:12b",
    fixed: bool = False,
    others: tuple[str, ...] = (),
    longer: bool = True,
    at_home: bool = False,
    before: str = "",
    asked: int = 2,
    only: bool = False,
):
    """What the page shows for a reply that ended like this: the sentence, then its buttons.

    *fixed*: it has looked since, and what was missing is there. *others* are in memory too.
    *longer*: this model can read more at once than it does now. *at_home*: LM Studio runs it.
    *before*: the model it was that ended so, when another has been chosen since. *asked*: how many
    questions the chat has. *only*: there is no other model that can answer."""
    if isinstance(error, Exception):
        error = {"how": "failed", "text": str(error), "code": getattr(error, "code", "other")}
    setup = (
        f"const state={{settings:{{models:[],model:{json.dumps(model)},"
        f"providers:{{openai:{{at_home:{json.dumps(at_home)}}}}}}}}}, mm={{catalog:null}},"
        f"mem={{available:true,rows:new Map(),also:new Map()}}, _ctxUsage={{adjustable:{json.dumps(longer)}}};"
        f"{json.dumps(others)}.forEach(name=>mem.rows.set(name,{{name,state:'loaded'}}));"
        "function modelState(){ return {kind:'idle'}; } function getOllama(){}"
        f"function readyModels(){{ return {json.dumps([] if only else [{'spec': 'another-one'}])}; }}"
        f"const note={{previousElementSibling:null,looked:{json.dumps(fixed)},"
        f"spec:{json.dumps(before or model)},parentElement:{{matches:()=>false,"
        f"querySelectorAll:()=>({{length:{asked}}})}}}};"
    )
    return page(
        f"(e=>{{ const ways=waysOut(e,note); return [endingText(e.text,ways),...ways.map(w=>w[0])]; }})({json.dumps(error)})",
        *_NAMING,
        "SAID_BY_BUTTON",
        "endingText",
        "namedAsHere",
        "isBig",
        "memKey",
        "memOthers",
        "providerOf",
        "providerName",
        "atHome",
        "BILLING",
        "waysOut",
        before=setup,
    )


@needs_node
def test_a_reply_that_failed_offers_what_its_advice_says() -> None:
    """Every failure ended in advice: start Ollama, open Settings, find Tuning, download it again,
    send the message once more. All of it was somewhere else in the app. The sentences are the
    server's own here, so one that is reworded has to keep its buttons."""
    from cagentic import engine, openai_client
    from cagentic import ollama_client as ollama

    too_big = (
        '{"error":"model requires more system memory (24.1 GiB) than is available (11.2 GiB)"}'
    )
    crash = '{"error":"CUDA error: an illegal memory access was encountered"}'
    assert _ending(ollama._http_error(500, too_big)) == [
        "This model ran out of memory: it needs 24.1 GB and 11.2 GB is free.",
        "Try another model",
        "Lower the context length",
        "Try again",
    ]
    # Said in other words where it is known that nothing else is in memory; the same buttons.
    alone = {"code": "no_memory", "text": ollama._explain_no_memory(too_big, others=False)}
    assert _ending({"how": "failed", **alone}) == _ending(ollama._http_error(500, too_big))
    # The menu would hold the model that has just failed, and no other.
    assert _ending(ollama._http_error(500, too_big), only=True)[1] == "Get another model"
    # Magnitude sizes the context itself, so that setting would do nothing for its models.
    full = ollama._http_error(500, too_big)
    assert _ending(full, model="magnitude:hf:a/b/c.gguf")[1:] == ["Try another model", "Try again"]
    # With other models in memory there is a better way than a smaller model.
    assert _ending(ollama._http_error(500, too_big), others=("gemma3:12b", "qwen3:8b"))[1:] == [
        "Unload the others",
        "Try another model",
        "Lower the context length",
    ]
    beside = _ending(full, model="magnitude:hf:a/b/c.gguf", others=("gemma3:12b",))
    assert beside[1:] == ["Unload the others", "Try another model"]
    said, *ways = _ending(ollama._http_error(500, crash, 131072))
    assert said.endswith("A large context size is the usual cause, and yours is 128K tokens.")
    assert ways == ["Lower the context length", "Try another model", "Try again"]
    said, *ways = _ending(ollama._http_error(500, crash, 8192))
    assert said.endswith("Try a smaller model, or update Ollama if it keeps happening.")
    assert ways == ["Try again", "Try another model"]

    away = ollama._chat_connection_error(
        "http://localhost:11434", ollama.requests.ConnectionError()
    )
    said, *ways = _ending(away)
    assert said == "Ollama isn't running, so the model can't answer."
    assert ways == ["Start Ollama", "Try another model"]
    assert _ending(away, fixed=True)[1:] == ["Try again", "Try another model"]
    # "Start Ollama" could only answer that there is none.
    none = {
        "how": "failed",
        "code": "not_running",
        "text": "Ollama isn't installed on this computer.",
    }
    assert _ending(none)[1:] == ["Get Ollama", "Try again", "Try another model"]
    remote = ollama._chat_connection_error(
        "http://10.0.0.2:11434", ollama.requests.ConnectionError()
    )
    assert _ending(remote)[1:] == ["Try again", "Change the address"]

    gone = ollama._http_error(404, '{"error":"model not found"}', model="qwen4:35b-a3b")
    assert _ending(gone) == [
        "Qwen4 35B A3B isn't installed.",
        "Try another model",
        "Download it",
    ]
    assert _ending(gone, fixed=True)[1:] == ["Try again", "Try another model"]

    lost = ollama._chat_connection_error(
        "http://localhost:11434", ollama.requests.ConnectionError(), began=True
    )
    assert _ending(lost)[1:] == ["Continue", "Try again"]
    slow = ollama._chat_connection_error("http://localhost:11434", ollama.requests.ReadTimeout())
    assert _ending(slow)[1:] == ["Try again", "Try another model", "Wait longer"]

    key, _again = openai_client.explain_refusal("OpenAI", 401, "", "gpt-9")
    assert _ending(RuntimeError(key), model="openai:gpt-9")[1:] == [
        "Change the key",
        "Try another model",
    ]
    name, _again = openai_client.explain_refusal("OpenAI", 404, "", "gpt-9")
    assert _ending(RuntimeError(name)) == [
        'OpenAI doesn\'t offer "gpt-9" to this key.',
        "Try another model",
    ]
    full_chat = {"how": "failed", "code": "too_long", "text": engine.TOO_LONG}
    assert _ending(full_chat) == [
        "This chat is too long for this model, even with the older messages summed up.",
        "Ask in a new chat",
        "Raise the context length",
    ]
    # One made for 2,048 tokens can't be given more, and in a new chat it may be too much as well.
    assert _ending(full_chat, longer=False)[1:] == ["Ask in a new chat", "Try another model"]
    at_most = {"how": "failed", "code": "too_long", "text": engine.TOO_LONG_AS_IT_IS}
    assert _ending(at_most, longer=False) == [
        "This chat is too long for this model, even with the older messages summed up.",
        "Ask in a new chat",
        "Try another model",
    ]
    # The first question of a chat, with a book pasted into it: a new chat is the same again.
    assert _ending(full_chat, asked=1)[1:] == ["Raise the context length", "Try another model"]
    assert _ending(at_most, longer=False, asked=1)[1:] == ["Try another model"]
    # LM Studio loads it with a length that is set there, so there the advice helps.
    said, *ways = _ending(full_chat, model="openai:qwen/qwen3-8b", longer=False, at_home=True)
    assert said == engine.TOO_LONG and ways == ["Ask in a new chat", "Try another model"]
    # "Add some on their website", and where that is was left to find out.
    unpaid, _again = openai_client.explain_refusal("OpenAI", 429, "insufficient_quota", "gpt-9")
    assert _ending(RuntimeError(unpaid), model="openai:gpt-9")[1:] == [
        "Add credit",
        "Try again",
        "Try another model",
    ]
    assert _ending(engine.STOPPED) == ["This reply was stopped.", "Try again"]
    assert _ending(engine.CUT_SHORT) == ["The reply reached its length limit.", "Continue"]
    assert _ending(engine.CONTEXT_FULL) == [
        "The reply ends here because the model's context is full.",
        "Continue",
        "Raise the context length",
    ]
    assert _ending(engine.CONTEXT_FULL, longer=False)[1:] == ["Continue"]
    # Another model was chosen since, also by way of the Models window. The old reason and its
    # buttons were all there was, and the question had to be typed again.
    for failure in (at_most, full, gone, away):
        assert _ending(failure, model="qwen3:0.6b", before="gemma3:12b")[1:] == [
            "Try again with Qwen3 0.6B",
            "Try another model",
        ]
    assert _ending(lost, model="qwen3:0.6b", before="gemma3:12b")[1:] == ["Continue", "Try again"]


@needs_node
def test_no_failure_sends_anybody_looking_for_a_setting() -> None:
    """Whatever the server says about Settings has a button beside it that goes there."""
    import ast

    there = {"Change the key", "Change the address", "Lower the context length", "Wait longer"}
    there |= {"Raise the limit", "Raise the context length", "Change it in Tuning"}
    said = []
    for file in ("ollama_client.py", "openai_client.py", "engine.py"):
        nodes = [*ast.walk(ast.parse((ASSETS.parent / file).read_text(encoding="utf-8")))]
        filled = [node.values for node in nodes if isinstance(node, ast.JoinedStr)]
        parts = {id(part) for values in filled for part in values}
        for values in filled + [[n] for n in nodes if id(n) not in parts]:
            texts = [part.value if isinstance(part, ast.Constant) else "x" for part in values]
            said.append("".join(text for text in texts if isinstance(text, str)))
    said = [text for text in said if re.search(r"in Settings > (?:Tuning|Models)\.", text)]
    said = [text for text in said if "Not enough free memory" not in text]  # said by the menu
    assert len(said) >= 8, said
    for text in said:
        ways = _ending({"how": "failed", "text": text, "code": "other"})[1:]
        assert there & set(ways), (text, ways)


# -- what a reply did on the way ---------------------------------------------

_ROW = """
const row=(name,how,on='',said='')=>({_tool:{...TOOLS[name],summary:on},querySelector:()=>({textContent:said}),
  classList:{contains:c=>c===how||c==='bad'&&how==='unrun'}});
"""


def _activity(*rows: tuple[str, ...]) -> str:
    """The one line over several steps of a reply, for steps of (tool, state, target)."""
    from cagentic.tool_labels import words

    tools = {name: words(name) for name in {row[0] for row in rows}}
    before = f"const TOOLS={json.dumps(tools)};{_ROW}"
    return page(
        f"toolActivityText({json.dumps(rows)}.map(r=>row(...r)))",
        "toolActivityText",
        before=before,
    )


@needs_node
def test_the_steps_of_a_reply_are_named_not_counted() -> None:
    """ "Used 3 tools" had to be opened to learn anything; most replies with tools said only that."""
    assert _activity(("web_search", "ok", "laptops")) == "Searched the web"
    assert (
        _activity(
            ("read_file", "ok", "a.md"),
            ("read_file", "ok", "b.md"),
            ("read_file", "ok", "b.md"),  # the second half of the same file
            ("run_bash", "ok", "git status"),
        )
        == "Read 2 files, ran a command"
    )
    assert _activity(("run_bash", "ok", "pytest"), ("run_bash", "ok", "pytest")) == "Ran 2 commands"
    many = ("list_dir", "read_file", "grep", "run_bash", "run_bash", "web_fetch")
    assert (
        _activity(*[(name, "ok", str(i)) for i, name in enumerate(many)])
        == "Looked in a folder, read a file, 4 more steps"
    )


@needs_node
def test_the_line_at_the_end_says_which_step_is_going_on() -> None:
    """Three lines used to say it, one of them above the text. A step that waits for an answer is
    not going on: its card says what it waits for."""
    row = """const row=(how,doing,asking)=>({classList:{contains:c=>c===how},_tool:{doing},_asking:asking});
    const wait={phase:'tool'}, said=rows=>{ live.toolRows=new Map(rows.map((r,i)=>[i,row(...r)])); return waitLabel(); };
    const live={};"""

    def said(*rows: tuple) -> str:
        names = ("waitLabel", "loadsInLine", "toolNow")
        return page(f"said({json.dumps(rows)})", *names, before=row)

    read = ("ok", "Reading a file", False)
    assert said(read, ("pending", "Running a command", False)) == "Running a command"
    first, second = ("pending", "Reading a file", False), ("pending", "Searching the web", False)
    assert said(first, second) == "Reading a file"
    assert said(("pending", "Running a command", True), second) == "Searching the web"


@needs_node
def test_steps_that_failed_or_never_ran_are_not_told_as_done() -> None:
    read, lost = ("read_file", "ok", "a.md"), ("read_file", "bad", "b.md")
    refused = ("run_bash", "unrun", "rm x")
    assert _activity(read, lost) == "Read a file, 1 failed"
    assert _activity(read, refused) == "Read a file, 1 not run"
    assert _activity(refused, refused) == "2 steps not run"
    # A command had been at work for a while when Stop came: "not run" was not true.
    cut = ("run_bash", "unrun", "npm test", "Stopped")
    assert _activity(read, cut) == "Read a file, 1 stopped"
    assert _activity(refused, cut) == "1 step not run, 1 stopped"
    # Naming two of many beside "6 failed" left open which six of how many.
    assert _activity(read, read, lost, lost, refused) == "5 steps, 2 failed, 1 not run"


@needs_node
def test_a_long_path_keeps_its_end() -> None:
    state = "const state={settings:{workspace:'C:\\\\Users\\\\Mete\\\\Documents'}};"
    path = (
        "C:\\Users\\Mete\\Documents\\Projects\\Website relaunch\\copy\\homepage headline ideas.md"
    )
    shown = page(f"[{json.dumps(path)},'notes.md','.'].map(pathEnd)", "pathEnd", before=state)
    assert shown == [
        "\u2026\\Website relaunch\\copy\\homepage headline ideas.md",
        "notes.md",
        "Documents",
    ]


@needs_node
def test_a_change_to_approve_reads_as_text_not_as_a_patch() -> None:
    """The card showed "--- a/packing-list.md", "@@ -0,0 +1,3 @@" and a "+" on every line."""
    from cagentic import diff

    fake = """
    const document={createElement:tag=>({tag,className:'',textContent:'',kids:[],setAttribute(){},appendChild(k){this.kids.push(k);}})};
    const shown=d=>{ const c=changeView(d); return [c.size,...c.view.kids.map(k=>[k.className,k.textContent.replace(/\\n$/,'')])]; };
    """

    def card(old: str, new: str) -> list:
        adds, dels = diff.stats(old, new)
        body = diff.render(old, new, "list.md", colorize=False, max_lines=8)
        patch = f"  list.md  +{adds} -{dels}\n{body}"
        return page(f"shown({json.dumps(patch)})", "changeView", before=fake)

    assert card("", "# List\n\n- Milk\n") == [
        "New, 3 lines",
        ["", "# List"],
        ["", ""],
        ["", "- Milk"],
    ]
    assert card("a\n- Milk\n", "a\n- Oat milk\n") == [
        "+1 \u22121",
        ["", "  a"],
        ["dd", "- - Milk"],
        ["da", "+ - Oat milk"],
    ]
    far = card("\n".join("abcdefghij"), "\n".join("abcdefghiX"))
    assert far[1] == ["dm", "Line 7"]
    long = card("", "\n".join("abcdefghijkl"))
    assert long[0] == "New, 12 lines" and long[-1] == ["dh", "\u2026 and 7 more lines"]
