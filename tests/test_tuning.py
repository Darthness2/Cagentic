"""Settings > Tuning: every local-model dial reaches Ollama, and automatic sends nothing.

Cagentic used to expose only temperature; context length and the rest meant editing the config
file. The rules worth pinning: load options go out with every request (Ollama reloads the model
when they change between two), sampling goes out with replies only, an untouched install sends
what it always did, and waiting longer to compact can't push the request past the window.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from cagentic import command_utils, hardware, reasoning, tuning
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient
from cagentic.providers import build_client
from cagentic.services.compact import approx_tokens as estimate_tokens

_ASSETS = Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")


class _Reply:
    def __init__(self, body: dict, status: int = 200) -> None:
        self.status_code = status
        self._body = body
        self.text = str(body)

    def json(self) -> dict:
        return self._body

    def iter_lines(self, decode_unicode: bool = False):
        import json

        yield json.dumps({**self._body, "done": True})

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


@pytest.fixture
def sent(monkeypatch) -> list[dict]:
    """Every request body posted to Ollama."""
    bodies: list[dict] = []

    def post(url, json=None, **kwargs):
        bodies.append({"url": url, **(json or {})})
        return _Reply({"message": {"role": "assistant", "content": "ok"}})

    monkeypatch.setattr("cagentic.ollama_client.requests.post", post)
    monkeypatch.setattr("cagentic.ollama_client.hang_up.post", post)  # a reply's, which Stop ends
    return bodies


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: {"ollama": []})
    (tmp_path / "root").mkdir()
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    return Gateway(agent, {"gateway": {"port": 19516}}, port=19516)


def test_every_dial_has_a_control_and_every_control_a_dial() -> None:
    assert set(re.findall(r'data-tune="(\w+)"', _HTML)) == set(tuning.BY_NAME)


def test_a_box_offers_no_number_that_is_refused() -> None:
    # "Enter a whole number from 1 to 16,384", and with 1 the batch size was refused.
    boxes = re.findall(r'<input[^>]*type="number"[^>]*data-tune[^>]*>', _HTML)
    assert len(boxes) > 12
    for box in boxes:
        name, low, high = (
            re.findall(rf'{a}="([^"]+)"', box)[0] for a in ("data-tune", "min", "max")
        )
        for number in (float(low), float(high)):
            assert tuning.problem(tuning.BY_NAME[name], number) is None, (name, number)


def test_automatic_sends_nothing_new(sent) -> None:
    client = build_client({}, "ollama")
    client.chat("m", [], options={"temperature": 0.4})
    # How long a reply may get is the context, and Ollama wouldn't end it there by itself.
    asked = sent[-1]
    assert set(asked["options"]) == {"temperature", "num_ctx", "num_predict"}
    assert asked["options"]["num_predict"] == asked["options"]["num_ctx"]
    assert "think" not in asked


def test_dials_reach_the_right_requests(gw, sent) -> None:
    result = gw.update_settings(
        {"tuning": {"num_ctx": 65536, "num_gpu": 0, "use_mmap": False, "top_k": 20, "seed": 7}}
    )
    assert "error" not in result
    gw.engine._chat_once(yield_deltas=False)
    reply = sent[-1]["options"]
    assert reply["num_ctx"] == 65536 and reply["num_gpu"] == 0 and reply["use_mmap"] is False
    assert reply["top_k"] == 20 and reply["seed"] == 7
    # The title is a different kind of request on the same loaded model.
    gw._ask_title(gw.engine.client, "test", [{"role": "user", "content": "hi"}])
    title = sent[-1]["options"]
    assert title["num_ctx"] == 65536 and title["num_gpu"] == 0 and title["use_mmap"] is False
    assert "top_k" not in title and "seed" not in title


def test_how_a_model_runs_is_not_put_down_to_a_dial_set_since(gw, sent, monkeypatch) -> None:
    """ "86% of it runs on the processor, because “Layers on the graphics card” is 7": that was set
    while a reply was written, and until its end the model runs with what it was loaded with."""
    row = {"name": "test", "size": 100, "size_vram": 14, "context_length": 8192}
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_kw: [row])
    gw.config["host"] = gw.engine.client.host
    gw.update_settings({"tuning": {"num_ctx": 8192}})
    gw._begin_reply(lambda *_: None)
    gw.engine._chat_once(yield_deltas=False)
    for layers, again in ((None, False), (7, True), (None, False)):
        gw.update_settings({"tuning": {"num_gpu": layers}})
        assert [m["reload"] for m in gw.memory_status()["models"]] == [again]


def test_a_dial_changed_during_a_reply_waits_for_its_end(gw, sent) -> None:
    # A reply that uses tools sends a request after each of them. With another context length from
    # the second one on, Ollama loaded the model again in the middle of the answer: minutes for a
    # big one, in which the page said "Thinking".
    gw.update_settings({"tuning": {"num_ctx": 8192}})
    gw._begin_reply(lambda *_: None)
    gw.engine._chat_once(yield_deltas=False)
    shown = gw.update_settings({"tuning": {"num_ctx": 65536, "num_gpu": 10, "top_k": 20}})
    assert (shown["tuning"]["num_ctx"], shown["tuning"]["num_gpu"]) == (65536, 10)
    gw.engine._chat_once(yield_deltas=False)
    second = sent[-1]["options"]
    assert second["num_ctx"] == 8192 and "num_gpu" not in second
    assert second["top_k"] == 20  # which needs no other load
    gw._end_reply()
    gw.engine._chat_once(yield_deltas=False)
    assert (sent[-1]["options"]["num_ctx"], sent[-1]["options"]["num_gpu"]) == (65536, 10)
    # And the next change counts at once again.
    gw.update_settings({"tuning": {"num_ctx": 4096}})
    gw.engine._chat_once(yield_deltas=False)
    assert sent[-1]["options"]["num_ctx"] == 4096


def test_a_model_chosen_during_a_reply_gets_what_is_set_before_its_end(gw, sent) -> None:
    # Its client was made when it was chosen. A dial set after that went to the one still answering,
    # and to the open chat's.
    chat = gw._open
    with chat.lock:  # as `run_turn` holds it
        gw._begin_reply(lambda *_: None)
        assert "error" not in gw.set_model("another")
        gw.new_chat()
        assert "error" not in gw.set_model("a-third-one")
        gw.update_settings({"tuning": {"num_predict": 300, "keep_alive": "1h", "num_ctx": 8192}})
        gw._end_reply(chat)
    chat.engine._chat_once(yield_deltas=False)
    asked = sent[-1]
    assert (asked["model"], asked["keep_alive"]) == ("another", "1h")
    assert (asked["options"]["num_predict"], asked["options"]["num_ctx"]) == (300, 8192)


def test_a_dial_goes_back_to_automatic(gw, sent) -> None:
    gw.update_settings({"tuning": {"num_gpu": 12, "top_p": 0.5}})
    result = gw.update_settings({"tuning": {"num_gpu": None, "top_p": None}})
    assert result["tuning"]["num_gpu"] is None
    gw.engine._chat_once(yield_deltas=False)
    assert not {"num_gpu", "top_p"} & set(sent[-1]["options"])


def test_an_empty_context_length_is_automatic(gw, sent) -> None:
    # The page says "leave a box empty for automatic", and emptying this one brought 32768 back.
    gw.update_settings({"tuning": {"num_ctx": 8192}})
    result = gw.update_settings({"tuning": {"num_ctx": None}})
    assert result["tuning"]["num_ctx"] is None
    # Automatic is a number all the same: left out, Ollama takes 4,096 and the tools alone fill it.
    gw.engine._chat_once(yield_deltas=False)
    assert sent[-1]["options"]["num_ctx"] == tuning.AUTO_CONTEXT
    assert command_utils.validate_config_value("ollama.num_ctx", None) is None


def test_the_length_0_7_0_saved_for_everybody_is_automatic(gw) -> None:
    # 0.7.0 wrote its default into every settings file. After the update Tuning showed the number as
    # the person's own choice, with an orange warning for every model made for less than 32K.
    gw.config["ollama"] = {"num_ctx": 32768}
    assert gw.get_settings()["tuning"]["num_ctx"] is None
    assert tuning.context_length(gw.config) == 32768
    # The file keeps the number, because 0.7.0 goes down to 8,192 when there is none.
    gw.update_settings({"tuning": {"top_k": 20}})
    assert gw.config["ollama"]["num_ctx"] == 32768


@pytest.mark.parametrize(("made_for", "automatic"), [(262144, 32768), (8192, 8192), (0, 32768)])
def test_the_page_is_told_what_automatic_is(gw, monkeypatch, made_for: int, automatic: int) -> None:
    # The page had no number for it and took 0: "0K tokens", in orange, on every new installation.
    monkeypatch.setattr(OllamaClient, "model_limits", lambda self, model: {"context": made_for})
    monkeypatch.setattr(gw, "_model_spec", "some-model")
    assert gw.tuning_status()["auto_context"] == automatic


def test_a_model_ollama_does_not_run_is_told_with_its_own_context(gw, monkeypatch) -> None:
    # The page showed Ollama's 64K for a model of Magnitude's, and the meter in the chat 128K.
    from cagentic import magnitude_client

    model = "hf:a/b/c.gguf"
    monkeypatch.setitem(magnitude_client._contexts, model, 131072)
    gw.update_settings({"tuning": {"num_ctx": 65536}})
    # Chosen while the old model is still answering, and once its engine has it.
    monkeypatch.setattr(gw, "_model_spec", f"magnitude:{model}")
    assert gw.tuning_status()["context"] == 131072
    gw.engine.state.update(active_model_spec=f"magnitude:{model}")
    assert gw.tuning_status()["context"] == gw.engine.context_usage()["limit"] == 131072


GB = hardware.GB


@pytest.mark.parametrize(
    ("computer", "size", "made_for", "longest"),
    [
        # 5 GB on a card of 16 GB: 32K are no problem, and somewhere above that it spills over.
        (
            hardware.Hardware(ram=63 * GB, vram=16 * GB),
            5e9,
            131072,
            {"good": 74752, "slow": 131072},
        ),
        (hardware.Hardware(ram=16 * GB, vram=8 * GB), 5e9, 131072, {"good": 10240, "slow": 113664}),
        # Nothing makes it fit the card, and nothing makes it fit the computer.
        (hardware.Hardware(ram=63 * GB, vram=16 * GB), 40e9, 131072, {"good": 0, "slow": 84992}),
        (hardware.Hardware(ram=16 * GB, vram=8 * GB), 40e9, 131072, {"good": 0, "slow": 0}),
        # What isn't known is not said.
        (hardware.Hardware(elsewhere=True), 5e9, 131072, {"good": None, "slow": None}),
        (hardware.Hardware(ram=63 * GB, vram=16 * GB), 0, 131072, {"good": None, "slow": None}),
        (hardware.Hardware(ram=32 * GB, unread=True), 5e9, 131072, {"good": None, "slow": None}),
    ],
)
def test_the_page_is_told_how_long_a_context_this_computer_can_give(
    gw, monkeypatch, computer, size, made_for, longest
) -> None:
    # 256K on a model that hardly fits was "Saved", and minutes later the load failed.
    row = {"name": "some:latest", "size": int(size), "details": {"family": "llama"}}
    monkeypatch.setattr(gw, "_models_here", lambda: [{"name": "other:7b", "size": 1}, row])
    monkeypatch.setattr(gw, "_computer", lambda: (computer, 32768))
    monkeypatch.setattr(OllamaClient, "model_limits", lambda self, model: {"context": made_for})
    monkeypatch.setattr(gw, "_model_spec", "some")
    assert gw.tuning_status()["longest"] == longest
    for name, tokens in longest.items():  # by the one rule for what fits
        for more in (0, 1024) if tokens and tokens < made_for else ():
            about = {"name": "some", "architecture": "llama", "context": tokens + more}
            within = hardware.fit(computer, int(size), **about) in ("good", name)
            assert within is not bool(more)


def test_a_model_that_is_not_listed_has_no_longest_context(gw, monkeypatch) -> None:
    monkeypatch.setattr(gw, "_models_here", lambda: [])
    monkeypatch.setattr(OllamaClient, "model_limits", lambda self, model: {"context": 0})
    monkeypatch.setattr(gw, "_model_spec", "some")
    assert gw.tuning_status()["longest"] == {"good": None, "slow": None}


def test_values_no_model_works_with_are_refused(gw) -> None:
    # One thread more than the processor has, and a model never finished loading; a batch of 1
    # crashed Ollama at every message; a context of 1 token was accepted.
    cores = os.cpu_count() or 1
    for dial, value in {"num_thread": cores + 1, "num_batch": 1, "num_ctx": 1}.items():
        result = gw.update_settings({"tuning": {dial: value}})
        assert result["error"], dial
        assert result["tuning"][dial] is None
    assert "error" not in gw.update_settings({"tuning": {"num_thread": cores}})
    # How many another computer has, nobody here knows.
    gw.config["host"] = "http://192.168.1.20:11434"
    assert "error" not in gw.update_settings({"tuning": {"num_thread": cores + 1}})


def test_too_many_threads_saved_earlier_are_not_sent(sent) -> None:
    cfg = {"ollama": {"num_thread": (os.cpu_count() or 1) + 1, "num_gpu": 3}}
    build_client(cfg, "ollama").chat("m", [])
    assert "num_thread" not in sent[0]["options"] and sent[0]["options"]["num_gpu"] == 3


def test_a_bad_value_is_refused_and_the_rest_saved(gw) -> None:
    result = gw.update_settings({"tuning": {"top_p": 3, "top_k": 10, "nonsense": 1}})
    assert "top_p" in result["error"] and "nonsense" in result["error"]
    assert result["tuning"]["top_p"] is None
    assert result["tuning"]["top_k"] == 10


def test_a_hand_broken_config_reads_as_the_default() -> None:
    cfg = {"ollama": {"top_k": "lots", "num_gpu": True}, "context": "x"}
    assert tuning.sample_options(cfg) == {} and tuning.load_options(cfg) == {}
    assert tuning.read(cfg, "compact_at") == 75


def test_reset_restores_every_dial_and_the_temperature(gw) -> None:
    gw.update_settings({"temperature": 1.1, "tuning": {"num_ctx": 4096, "top_k": 3}})
    result = gw.update_settings({"tuning_reset": True})
    assert result["tuning"] == tuning.defaults()
    assert result["temperature"] is None
    assert gw.engine.client.num_ctx == 32768


def test_thinking_off_is_said_out_loud(sent) -> None:
    client = OllamaClient(think=False)
    list(client.chat_stream("m", []))
    assert sent[-1]["think"] is False  # left out, a reasoning model still reasons


def test_one_request_can_ask_for_no_thoughts(sent) -> None:
    """After a model went round in circles it is asked for its answer only. The next message may be
    thought about again."""
    client = OllamaClient()
    once = {"temperature": 0.4, "think": False}
    list(client.chat_stream("m", [], options=once))
    client.chat("m", [], options=once)
    for body in sent:
        assert body["think"] is False and body["options"]["temperature"] == 0.4
        assert "think" not in body["options"]  # Ollama has no such option there
    assert once == {"temperature": 0.4, "think": False}
    list(client.chat_stream("m", [], options={"temperature": 0.4}))
    assert sent[-1]["think"] is True


# How the chat templates end that `/api/show` gives for real models (Dec 2026).
_ENDS = {
    # hf.co/Qwen/Qwen3-4B-GGUF: thinks whatever it is asked, but goes on after an empty thought
    "qwen3": "<think>{{ .Thinking }}</think>\n{{ end -}}\n{{ .Content }}{{ end }}\n"
    '{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant\n<think>\n{{ end }}\n{{- end }}',
    # unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF: thinks, and that's that
    "r1": "{% if add_generation_prompt and not ns.is_tool %}{{'<|Assistant|><think>\\n'}}{% endif %}",
    # unsloth/Qwen3.5-0.8B-GGUF: does as it is told
    "qwen3.5": "{{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- endif %}\n{%- endif %}",
    # SimeronAI/Marlin-9B: does as it is told too, the other way round
    "marlin": "{%- if add_generation_prompt %}\n    {%- if enable_thinking is defined and "
    "enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- else %}\n"
    "        {{- '<think>\\n' }}\n    {%- endif %}\n{%- endif %}",
    # AtomicChat/Muse-Glimmer-1.5-30B-GGUF: always thinks, as hard as the instructions say
    "glimmer": "{%- if 'reasoning strength:' not in ((ns.instructions if ns.instructions else '') "
    "| lower) -%}{{- 'Reasoning strength: 512.' -}}{%- endif -%}"
    "{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}",
}


@pytest.fixture
def templates(monkeypatch) -> list[tuple[str, dict]]:
    """An Ollama with the models of `_ENDS`. Every request it gets, by what was asked."""
    asked: list[tuple[str, dict]] = []

    def post(url, json=None, **kwargs):
        asked.append((url.rsplit("/", 1)[-1], json))
        if url.endswith("/api/show"):
            return _Reply({"template": _ENDS[json["model"]], "capabilities": ["thinking"]})
        if url.endswith("/api/generate"):
            return _Reply({"response": "Cat names"})
        return _Reply({"message": {"role": "assistant", "content": "ok"}})

    monkeypatch.setattr("cagentic.ollama_client.requests.post", post)
    monkeypatch.setattr("cagentic.ollama_client.hang_up.post", post)
    monkeypatch.setattr("cagentic.ollama_client._TEMPLATES", {})
    return asked


def test_no_thoughts_from_a_model_that_thinks_whatever_it_is_asked(templates) -> None:
    """Qwen3 from Hugging Face went on thinking with thinking switched off, and because Ollama
    then no longer sorts thoughts out, they stood there as the answer for half a minute. A chat's
    name, asked for without thoughts too, was thrown away."""
    client = OllamaClient(think=False)
    chat = [{"role": "user", "content": "hi"}]
    list(client.chat_stream("qwen3", chat))
    client.chat("qwen3", chat, think=False)
    client.short_answer("qwen3", "Name this chat")
    assert [what for what, _ in templates] == ["show", "chat", "chat", "chat"]  # asked once
    for _, body in templates[1:]:
        assert body["think"] is False
        assert body["messages"][-1] == {"role": "assistant", "content": "", "thinking": "\n\n"}
        assert body["messages"][-2]["role"] == "user"
    assert chat == [{"role": "user", "content": "hi"}]
    client.think = None
    list(client.chat_stream("qwen3", chat))
    assert templates[-1][1]["messages"] == chat and templates[-1][1]["think"] is True


def test_what_cant_be_kept_from_thinking_is_sorted_at_least(templates) -> None:
    client = OllamaClient(think=False)
    chat = [{"role": "user", "content": "hi"}]
    list(client.chat_stream("r1", chat))
    assert templates[-1][1]["think"] is True and templates[-1][1]["messages"] == chat
    list(client.chat_stream("qwen3.5", chat))
    assert templates[-1][1]["think"] is False and templates[-1][1]["messages"] == chat


def test_tuning_says_when_a_model_leaves_no_choice(monkeypatch) -> None:
    told = {}
    monkeypatch.setattr("cagentic.ollama_client.hang_up.post", lambda *a, **k: _Reply(told))
    for name, says in {"qwen3": None, "qwen3.5": None, "r1": "always"}.items():
        told = {"template": _ENDS[name], "capabilities": ["completion", "thinking"]}
        assert OllamaClient().model_limits(name).get("thinks") == says
    told = {"template": "{{ .Prompt }}", "capabilities": ["completion"]}
    assert OllamaClient().model_limits("gemma3").get("thinks") == "never"
    # Gemma 4 from Hugging Face, which Ollama doesn't list as thinking.
    told["template"] = "{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}"
    assert "thinks" not in OllamaClient().model_limits("gemma4")
    assert 'id="tnThinkHint"' in _HTML


def test_thinking_off_is_not_turned_around_for_a_model_with_a_choice(templates) -> None:
    """Marlin 9B was taken for one that always thinks, and told to: it wrote the name of the chat
    into its thoughts, and the chat kept what the person had typed (Mete, Dec 2026)."""
    client = OllamaClient(think=False)
    client.short_answer("marlin", "Name this chat")
    list(client.chat_stream("marlin", [{"role": "user", "content": "hi"}]))
    assert [body["think"] for what, body in templates if what == "chat"] == [False, False]
    assert "thinks" not in client.model_limits("marlin")


def test_a_model_that_goes_by_a_strength_is_told_the_least(templates) -> None:
    """Muse Glimmer 1.5 thought about the name of a chat first, at full strength, so that it came
    after the first reply (Mete, Dec 2026)."""
    client = OllamaClient(think=False)
    chat = [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "hi"}]
    assert client.short_answer("glimmer", "Name <|eot|>this chat") == "Cat names"
    list(client.chat_stream("glimmer", chat))
    client.think = None
    list(client.chat_stream("glimmer", chat))
    [name] = [body for what, body in templates if what == "generate"]
    assert name["raw"] and name["prompt"].endswith(
        "user<|message|>Name this chat<|eot|><|start|>assistant to=user<|message|>"
    )
    off, on = [body for what, body in templates if what == "chat"]
    assert name["options"]["num_ctx"] == off["options"]["num_ctx"]  # or it is loaded again
    assert off["messages"][0]["content"] == "Be kind.\n\nReasoning strength: 8."
    assert on["messages"] == chat


@pytest.mark.parametrize(
    "thoughts, name", [("Cat names", "Cat names"), ("Okay.\nThey ask about cats.", "")]
)
def test_an_answer_that_is_all_in_the_thoughts(monkeypatch, thoughts, name) -> None:
    said = {"message": {"content": "", "thinking": thoughts}, "done_reason": "stop"}
    monkeypatch.setattr("cagentic.ollama_client.hang_up.post", lambda *a, **k: _Reply(said))
    assert OllamaClient().short_answer("marlin", "Name this chat") == name


def test_a_model_that_thinks_whatever_it_is_told_still_names_a_chat(monkeypatch) -> None:
    """DeepSeek R1 and LFM2.5 Thinking (Ollama 0.40.25, Dec 2026): the 32 tokens for the name were
    over in the middle of their thoughts, and every chat was called what the person had typed."""
    bodies: list[dict] = []

    def post(url, json=None, **kwargs):
        if url.endswith("/api/show"):
            return _Reply({"capabilities": ["completion", "thinking"]})
        bodies.append(json)
        message = {"role": "assistant", "content": "", "thinking": "Okay, so I need to"}
        if json["options"]["num_predict"] < 400:
            return _Reply({"message": message, "done_reason": "length"})
        return _Reply({"message": {**message, "content": "Cat names"}, "done_reason": "stop"})

    monkeypatch.setattr("cagentic.ollama_client.requests.post", post)
    monkeypatch.setattr("cagentic.ollama_client._THINK_ANYWAY", set())
    assert OllamaClient().short_answer("r1", "Name it") == "Cat names"
    assert OllamaClient().short_answer("r1", "Name it") == "Cat names"
    assert len(bodies) == 3  # it isn't asked for the impossible twice


def test_thinking_off_reaches_a_model_that_is_not_listed_as_thinking(monkeypatch) -> None:
    """Gemma 4 from Hugging Face isn't, and thinks unless it is told not to. "Ollama refuses the
    field" was only true of the yes: with thinking off it went on, and its chats got no name."""
    bodies: list[dict] = []

    def post(url, json=None, **kwargs):
        if url.endswith("/api/show"):
            return _Reply({"capabilities": ["completion", "tools"]})
        bodies.append(json)
        if json.get("think"):
            return _Reply({"error": '"gemma4" does not support thinking'}, 400)
        return _Reply({"message": {"role": "assistant", "content": "Cat names"}})

    monkeypatch.setattr("cagentic.ollama_client.requests.post", post)
    client = OllamaClient()
    assert client.short_answer("gemma4", "Name it") == "Cat names"
    for client.think in (True, False, False):  # the first time it isn't known what the model can
        assert list(client.chat_stream_assembled("gemma4", []))
    asked = [body.get("think") for body in bodies]
    assert asked == [False, True, None, False, False]
    bodies.clear()
    monkeypatch.setattr(
        "cagentic.ollama_client.known_facts", lambda *_a: {"can": ["completion"], "context": 0}
    )
    for client.think in (True, False):
        assert list(client.chat_stream_assembled("gemma4", []))
    assert [body.get("think") for body in bodies] == [None, False]


def test_thinking_off_survives_a_model_that_refuses_the_field(monkeypatch) -> None:
    bodies: list[dict] = []

    def post(url, json=None, **kwargs):
        bodies.append(json)
        if "think" in json:
            return _Reply({"error": '"m" does not support thinking'}, 400)
        return _Reply({"message": {"role": "assistant", "content": "ok"}})

    monkeypatch.setattr("cagentic.ollama_client.requests.post", post)
    client = OllamaClient(think=False)
    assert client.chat("m", [])["content"] == "ok"
    assert len(bodies) == 2
    events = list(client.chat_stream_assembled("m", []))
    assert events[-1][1]["message"]["content"] == "ok"
    assert len(bodies) == 3  # the refusal was remembered


def test_compacting_later_still_leaves_room_for_the_tools(gw, monkeypatch) -> None:
    gw.config["model"] = "test"
    gw.update_settings({"tuning": {"num_ctx": 32768, "compact_at": 95}})
    monkeypatch.setattr(gw.engine, "_tool_schema_tokens", lambda: 9000)
    # The threshold counts everything the model reads, tools included, like the meter does.
    assert gw.engine.compact_threshold() == 32768 - 2048
    gw.update_settings({"tuning": {"compact_at": 60}})
    assert gw.engine.compact_threshold() == int(32768 * 0.6)
    # Lower than the instructions and tools alone would condense every message; the chat always
    # keeps a fifth of the window.
    gw.update_settings({"tuning": {"compact_at": 30}})
    fixed = estimate_tokens(gw.engine.messages[:1]) + 9000
    assert gw.engine.compact_threshold() == int(fixed + 32768 * 0.2)


def test_steps_per_message_is_a_limit(gw, sent, monkeypatch) -> None:
    gw.update_settings({"tuning": {"max_steps": 1}})
    call = {"function": {"name": "get_time", "arguments": {}}}
    monkeypatch.setattr(
        gw.engine,
        "_chat_once",
        lambda **kw: ({"role": "assistant", "content": "", "tool_calls": [call]}, {}),
    )
    gw.engine.stream = False
    events = list(gw.engine.submit_message("go"))
    assert any(e.kind == "error" and "limit (1)" in e.data["text"] for e in events)


def test_model_limits_reads_only_what_ollama_reports(monkeypatch) -> None:
    shown = {
        "model_info": {
            "general.architecture": "qwen3",
            "qwen3.context_length": 40960,
            "qwen3.block_count": 36,
            "qwen3.vision.block_count": 99,
        },
        "parameters": 'stop "<|im_end|>"\ntop_k 20\ntop_p 0.95',
    }
    monkeypatch.setattr("cagentic.ollama_client.requests.post", lambda *a, **k: _Reply(shown))
    limits = OllamaClient().model_limits("qwen3:8b")
    assert limits == {
        "context": 40960,
        "layers": 36,
        "parameters": {"top_k": "20", "top_p": "0.95"},
    }


def test_the_terminal_accepts_the_same_dials() -> None:
    assert command_utils.validate_config_value("ollama.top_k", 40) is None
    assert command_utils.validate_config_value("ollama.min_p", 2)
    assert command_utils.validate_config_value("ollama.keep_alive", "-1")  # Ollama rejects it
    assert command_utils.validate_config_value("ollama.keep_alive", -1) is None


# -- what nobody chose -------------------------------------------------------

_MUSE = {
    "template": "{%- if 'reasoning strength:' not in instructions -%}{{ tools }}",
    "model_info": {
        "general.sampling.temp": 1,
        "general.sampling.top_p": 0.949999988079071,
        "general.sampling.top_k": 64,
    },
    "capabilities": ["completion", "tools"],
}


def _asked(sent, monkeypatch, shown: dict, options: dict, think=None) -> dict:
    monkeypatch.setattr("cagentic.ollama_client._TEMPLATES", {})
    monkeypatch.setattr(OllamaClient, "_show", lambda self, model: shown)
    client = OllamaClient("http://127.0.0.1:1", think=think)
    said = [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "hi"}]
    list(client.chat_stream("muse", said, None, options))
    assert said[0]["content"] == "Be kind.", "the chat itself stays as it is"
    return sent[-1]


def test_a_model_keeps_the_temperature_it_came_with(sent, monkeypatch) -> None:
    """Every model got 0.4. Muse Glimmer 1.5 is made for 1.0, and its file says so (Jan 2027)."""
    body = _asked(sent, monkeypatch, _MUSE, {"effort": "medium"})
    assert "temperature" not in body["options"] and "effort" not in body["options"]
    body = _asked(sent, monkeypatch, {"parameters": "temperature 0.3"}, {"effort": "medium"})
    assert "temperature" not in body["options"]
    # One that says nothing would get 0.8 from Ollama.
    body = _asked(sent, monkeypatch, {"template": "{{ .Prompt }}"}, {"effort": "medium"})
    assert body["options"]["temperature"] == 0.6
    # And what somebody chose is what it gets.
    body = _asked(sent, monkeypatch, _MUSE, {"effort": "medium", "temperature": 0.2})
    assert body["options"]["temperature"] == 0.2


def test_the_page_says_what_automatic_means_for_this_model(monkeypatch) -> None:
    monkeypatch.setattr(OllamaClient, "_show", lambda self, model: _MUSE)
    own = OllamaClient("http://127.0.0.1:1").model_limits("muse")["parameters"]
    assert own == {"temperature": "1", "top_p": "0.95", "top_k": "64"}


@pytest.mark.parametrize("effort, strength", [("low", 8), ("medium", 32), ("high", 256)])
def test_the_effort_says_how_much_muse_glimmer_thinks(sent, monkeypatch, effort, strength) -> None:
    """Its template says 512, the most there is, unless the instructions name a number."""
    body = _asked(sent, monkeypatch, _MUSE, {"effort": effort})
    assert body["messages"][0]["content"] == f"Be kind.\n\nReasoning strength: {strength}."
    # Switched off it thinks as little as it can, whatever the effort.
    body = _asked(sent, monkeypatch, _MUSE, {"effort": effort}, think=False)
    assert body["messages"][0]["content"] == "Be kind.\n\nReasoning strength: 8."


def test_a_model_with_levels_gets_the_effort_as_one(sent, monkeypatch) -> None:
    levels = {"template": "Reasoning: {{ .ThinkLevel }}"}
    assert _asked(sent, monkeypatch, levels, {"effort": "high"})["think"] == "high"
    assert _asked(sent, monkeypatch, {"template": "<think>"}, {"effort": "high"})["think"] is True


_QWEN = {
    "template": "{%- set r = content.split('</think>')[0] %}{{ '<think>' + m.reasoning_content }}"
    "{%- if enable_thinking %}<think>{%- endif %}",
    "capabilities": ["completion", "thinking"],
}


class _Thinks(_Reply):
    """A model that thinks for 20,000 tokens, unless its thoughts come back closed."""

    def iter_lines(self, decode_unicode: bool = False):
        import json

        went_on = self._body["messages"][-1]["role"] == "assistant"
        for _ in range(0 if went_on else 20000):
            yield json.dumps({"message": {"role": "assistant", "thinking": "hm "}})
        yield json.dumps({"message": {"role": "assistant", "content": "42"}})
        yield json.dumps({"message": {}, "done": True, "eval_count": 1 if went_on else 20001})


@pytest.mark.parametrize(
    "shown, effort, most",
    [
        (_QWEN, "low", 512),
        (_QWEN, "medium", 4096),
        (_QWEN, "high", 16384),
        ({"modelfile": "FROM x\nRENDERER qwen3.5\n", "template": "{{ .Prompt }}"}, "low", 512),
        # This template would throw the thoughts away, and no template says how they are written.
        ({"template": "<think>{{ content.split('</think>')[-1] }}"}, "low", None),
        ({"template": "{{ .Prompt }}"}, "low", None),
    ],
)
def test_the_effort_ends_the_thoughts_of_a_model_without_levels(
    monkeypatch, shown, effort, most
) -> None:
    """The effort was only told to it in words, and Qwen 3.5 thought as long on Low (Jan 2027)."""
    asked: list[dict] = []
    monkeypatch.setattr("cagentic.ollama_client._TEMPLATES", {})
    monkeypatch.setattr(OllamaClient, "_show", lambda self, model: shown)
    monkeypatch.setattr(
        "cagentic.ollama_client.hang_up.post",
        lambda url, json=None, **kw: asked.append(json) or _Thinks(json),
    )
    # Windows' clock stands still for 15 ms, and a quick model thinks that fast.
    monkeypatch.setattr("cagentic.ollama_client.time.monotonic_ns", lambda: 5)
    chat = [{"role": "user", "content": "6 times 7?"}]
    events = list(
        OllamaClient("http://127.0.0.1:1", num_ctx=32768).chat_stream_assembled(
            "q", chat, None, {"effort": effort}
        )
    )
    done = events[-1][1]
    thoughts = "".join(text for kind, text in events if kind == "thinking")
    assert done["message"]["content"] == "42" and done["message"]["thinking"] == thoughts
    assert thoughts.count("hm") == (most or 20000)
    assert len(chat) == 1, "the chat itself stays as it is"
    if most:
        assert [m["role"] for m in asked[1]["messages"]] == ["user", "assistant"]
        handed_back = asked[1]["messages"][1]["content"]
        assert handed_back == f"<think>\n{thoughts.strip()}\n</think>\n\n"
        assert done["eval_count"] > most, "what it thought counts as written"
    else:
        assert len(asked) == 1


def test_thoughts_leave_half_of_a_small_context_for_the_answer() -> None:
    assert reasoning.budget("high", 8192) == 4096
    assert reasoning.budget("low", 8192) == 512
    assert reasoning.budget("nonsense", 8192) == 0


def test_a_cloud_model_through_ollama_hears_the_effort_if_it_knows_levels(
    sent, monkeypatch
) -> None:
    monkeypatch.setattr("cagentic.ollama_client._TEMPLATES", {})
    for values, think in (([False, "low", "medium", "high"], "low"), ([True, False], True)):
        shown = {"thinking": {"values": values}, "capabilities": ["thinking"]}
        monkeypatch.setattr(OllamaClient, "_show", lambda self, model, shown=shown: shown)
        monkeypatch.setattr("cagentic.ollama_client._TEMPLATES", {})
        client = OllamaClient("http://127.0.0.1:1")
        list(client.chat_stream("big:671b-cloud", [], None, {"effort": "low"}))
        assert sent[-1]["think"] == think


_HUGGING_FACE = """\
temperature                    0.7
stop                           "<|message_system|>"
stop                           "<|content_text|>"
stop                           "<|end_message|>"
stop                           "<|message_user|>"
stop                           "<|message_model|>"
stop                           "<|content_model_end_sampling|>"
stop                           "<|message_user|><|content_text|>\""""


@pytest.mark.parametrize(
    "parameters, stops",
    [
        (_HUGGING_FACE, []),  # Inkling 2
        (_HUGGING_FACE + '\nstop    "The end."', ["The end."]),  # somebody's own stays
        ('stop "<|start|>"\nstop "<|channel|>"\nstop "tart|>user<|message|>"', []),  # gpt-oss
        ('stop "<|im_start|>"\nstop "<|im_end|>"', None),  # Qwen 3, which begins with neither
        ("temperature 0.7", None),
    ],
)
def test_a_model_is_not_stopped_at_the_mark_it_begins_with(
    sent, monkeypatch, parameters, stops
) -> None:
    """Every reply of Inkling 2 from Hugging Face was over after one token, and empty (Jan 2027)."""
    monkeypatch.setattr("cagentic.ollama_client._TEMPLATES", {})
    monkeypatch.setattr(OllamaClient, "_show", lambda self, model: {"parameters": parameters})
    client = OllamaClient("http://127.0.0.1:1")
    list(client.chat_stream("hf.co/x/Inkling:IQ3_S", [], None, {}))
    assert (sent[-1].get("options") or {}).get("stop") == stops


def test_the_old_temperature_counts_only_where_somebody_chose_it(tmp_path, monkeypatch) -> None:
    """0.4 was saved into most files as the standard value. Chosen on the page, it stays."""
    import json

    from cagentic import config

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    config.config_dir().mkdir(parents=True)
    config.config_path().write_text(json.dumps({"temperature": 0.4}), encoding="utf-8")
    cfg = config.load()
    assert cfg["temperature"] is None
    cfg["user_name"] = "Sam"
    config.save(cfg)
    assert config.load()["temperature"] is None
    cfg["temperature"] = 0.4
    config.save(cfg)
    assert config.load()["temperature"] == 0.4


def test_back_to_automatic(gw) -> None:
    assert gw.update_settings({"temperature": 0.9})["temperature"] == 0.9
    assert gw.update_settings({"temperature": None})["temperature"] is None
    assert gw.engine.temperature is None and "temperature" not in gw.engine._reply_options()
