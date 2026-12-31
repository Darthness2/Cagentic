"""Load and unload buttons: putting a local model in memory, or freeing it, on request.

Dec 2026, Mete: "make it so you can load and unload models easily". The rules worth pinning are
the ones that would fail quietly: a load has to send the options the next message sends (or Ollama
reloads the model and the wait comes back), "Unload right away" must not undo a load made on
purpose, and Unload pressed while a model is still loading has to win.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from cagentic import desktop, hang_up, hardware, model_memory, ollama_client
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.hang_up import Call
from cagentic.model_memory import Latest, ModelMemory
from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError


def _in(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


class FakeOllama:
    host = "http://localhost:11434"

    def __init__(self) -> None:
        self.inside: dict[str, dict] = {}
        self.gate = threading.Event()
        self.gate.set()
        self.load_error: Exception | None = None
        self.up = True
        self.awake = threading.Event()  # cleared: the program is there, but answers nothing
        self.awake.set()
        self.files: list[dict] = []
        self.replying = False
        self.cuts = 0  # so many loads lose their connection
        self.asked: list[str] = []
        self.unloads: list[str] = []

    def load(self, model: str, call: Call | None = None) -> None:
        self.asked.append(model)
        while not self.gate.wait(0.01):
            if call is not None and call.ended:
                raise OllamaError("hung up")
        if not self.up:
            raise OllamaUnreachableError("nothing is listening")
        if self.cuts:
            self.cuts -= 1
            raise OllamaUnreachableError("closed without a response")
        if self.load_error:
            raise self.load_error
        self.inside[model] = {"name": model, "size": 100, "size_vram": 75}

    def unload(self, model: str, timeout: float = 5) -> bool:
        self.unloads.append(model)
        assert self.awake.wait(5)
        if self.replying:  # as the real one does: it goes when the answer it is writing is done
            self.inside[model]["expires_at"] = _in(0)
        else:
            self.inside.pop(model, None)
        return self.up

    def list_models_detailed(self) -> list[dict]:
        return self.files

    def loads_again(self, m: dict) -> bool:
        return False

    def loaded_models(self, strict: bool = False, timeout: float = 5) -> list[dict]:
        assert self.awake.wait(5)
        if not self.up:
            raise OllamaUnreachableError("nothing is listening")
        return list(self.inside.values())


def _states(memory: ModelMemory) -> dict[str, str]:
    return {m["name"]: m["state"] for m in memory.status()["models"]}


def _loading_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "cagentic-model-load"]


def _until(check) -> None:
    deadline = time.monotonic() + 5
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize(
    ("name", "family", "mixture"),
    [
        ("qwen4:35b-a3b", "qwen4", True),  # by its name
        ("my-own-name", "qwen3moe", True),  # by its kind
        ("llama3.3:70b", "llama", False),
    ],
)
def test_a_loaded_model_says_whether_a_part_on_the_processor_is_fine(name, family, mixture) -> None:
    """A mixture of experts is recommended for just that, and Tuning called it slow, in orange."""
    row = model_memory._loaded_row({"name": name, "details": {"family": family}, "size": 100})
    assert (row["mixture"], row["cpu_percent"]) == (mixture, 100)


def test_a_load_is_reported_while_it_runs_and_when_it_is_in() -> None:
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("qwen3:8b")
    memory.load("qwen3:8b")  # a double click is one load
    assert _states(memory) == {"qwen3:8b": "loading"}
    fake.gate.set()
    _until(lambda: _states(memory) == {"qwen3:8b": "loaded"})
    row = memory.status()["models"][0]
    assert (row["size"], row["vram"], row["cpu_percent"]) == (100, 75, 25)
    memory.unload("qwen3:8b")
    _until(lambda: _states(memory) == {})


def _beside_a_reply(monkeypatch, vram: int) -> tuple[FakeOllama, set[str], ModelMemory]:
    """A reply is being written by a model of 6 GB, on a graphics card of *vram*."""
    monkeypatch.setattr(
        hardware, "detect", lambda: hardware.Hardware(ram=64 * GB, vram=vram * GB, gpu="A card")
    )
    fake, busy = FakeOllama(), {"first"}
    fake.files = [{"name": "second", "size": 5 * GB}]
    fake.inside["first"] = {"name": "first", "size": 6 * GB, "size_vram": 6 * GB}
    return fake, busy, ModelMemory(lambda: fake, answering=busy.__contains__)


def _why(memory: ModelMemory, model: str) -> str:
    rows = {m["name"]: m for m in memory.status()["models"]}
    return rows[model]["waits_for"] if model in rows else "no row"


@pytest.mark.parametrize("vram, says", [(16, "program"), (48, "")])
def test_a_load_behind_the_second_answer_of_another_program_says_so_too(
    monkeypatch, vram, says
) -> None:
    """Then `/api/ps` goes on telling the time from its first answer. An idle model would have gone
    at once, though, if there can't be room for both. Where there may be, nothing is claimed."""
    fake, _, memory = _beside_a_reply(monkeypatch, vram)
    fake.files = [{"name": "second", "size": 14 * GB}]
    fake.inside["first"]["expires_at"] = _in(240)
    memory._answering = lambda model: False  # it is another program that asks it
    fake.gate.clear()
    memory.load("second")
    _until(lambda: fake.asked == ["second"])
    assert _why(memory, "second") == ""  # it may be on its way out
    time.sleep(1.7)
    _until(lambda: _why(memory, "second") == says)
    # An older Ollama lists a model while it comes in, and then it does.
    fake.inside["second"] = {"name": "second", "size": 14 * GB, "size_vram": 14 * GB}
    _until(lambda: _why(memory, "second") == "")
    fake.gate.set()
    _until(lambda: not _loading_threads())


def test_a_load_behind_another_programs_answer_does_not_claim_to_be_loading(monkeypatch) -> None:
    """`ollama run` writes a long answer in a terminal, and there is room for one model: the app said
    "Loading 1m 3s" with nothing loading. Ollama never says that a load waits. The model that has to
    go for it has no time left from then on, though, and is there all the same."""
    fake = FakeOllama()
    fake.gate.clear()
    fake.inside["theirs"] = {"name": "theirs", "size": 100, "size_vram": 100}
    fake.inside["theirs"]["expires_at"] = _in(240)
    memory = ModelMemory(lambda: fake)
    memory.load("mine")
    _until(lambda: fake.asked == ["mine"])
    assert _why(memory, "mine") == ""  # for all we know there is room for both
    fake.inside["theirs"]["expires_at"] = _in(0)
    _until(lambda: _why(memory, "mine") == "program")
    ours = {(fake.host, "theirs"): ollama_client._Use(running=1)}
    monkeypatch.setattr(ollama_client, "_USES", ours)
    assert _why(memory, "mine") == "reply"
    del fake.inside["theirs"]
    _until(lambda: _why(memory, "mine") == "")
    fake.gate.set()
    _until(lambda: _states(memory) == {"mine": "loaded"})


def test_a_model_that_is_to_go_after_the_reply_is_loaded_until_then() -> None:
    # "Unload right away" with two chats at once: the end of the first reply is where the model was
    # to go, and "Unloading…" stood over it for as long as it wrote the second one.
    fake, busy = FakeOllama(), {"big"}
    fake.inside["big"] = {"name": "big", "size": 100, "size_vram": 75}
    memory = ModelMemory(lambda: fake, answering=busy.__contains__)
    memory.unload("big", asked_for=False)
    time.sleep(0.05)
    assert _states(memory) == {"big": "loaded"}
    # Or the page, which looks again when the time is up, showed it as loaded for 20 s more.
    assert memory.status()["models"][0]["expires_in"] == 1
    memory.unload("big")  # and now somebody asks for it: then that is what it says
    assert _states(memory) == {"big": "unloading"} and fake.unloads == []
    busy.clear()
    _until(lambda: _states(memory) == {})
    assert fake.unloads == ["big"]


def test_a_load_does_not_push_out_the_model_of_a_reply(monkeypatch) -> None:
    # A model chosen in a second chat while the first one was answered. Ollama has such a load wait
    # for the request under way and says nothing: "Loading 3m". Then it freed the first model
    # between two steps of its reply, which had it loaded all over again for the next one.
    fake, busy, memory = _beside_a_reply(monkeypatch, vram=8)
    memory.load("second")
    _until(lambda: _why(memory, "second") == "reply")
    time.sleep(0.1)
    assert fake.asked == []
    busy.clear()
    _until(lambda: _states(memory).get("second") == "loaded")


def test_a_load_waits_for_nothing_where_both_models_fit(monkeypatch) -> None:
    fake, _busy, memory = _beside_a_reply(monkeypatch, vram=24)
    memory.load("second")
    _until(lambda: _states(memory).get("second") == "loaded")


def test_a_load_that_waits_for_a_reply_can_be_cancelled(monkeypatch) -> None:
    fake, _busy, memory = _beside_a_reply(monkeypatch, vram=8)
    memory.load("second")
    _until(lambda: _why(memory, "second") == "reply")
    memory.unload("second")
    _until(lambda: not _loading_threads())
    assert fake.asked == [] and _states(memory) == {"first": "loaded"}


def test_a_load_goes_after_one_that_a_message_waits_for(monkeypatch) -> None:
    fake, busy, memory = _beside_a_reply(monkeypatch, vram=8)
    fake.inside.clear()
    fake.gate.clear()
    memory.load("first")  # for the message
    _until(lambda: fake.asked == ["first"])
    memory.load("second")
    _until(lambda: _why(memory, "second") == "load")
    fake.gate.set()
    _until(lambda: _why(memory, "second") == "reply")
    assert fake.asked == ["first"]
    busy.clear()
    _until(lambda: _states(memory).get("second") == "loaded")


def test_a_load_that_looked_as_the_first_one_ended_still_waits(monkeypatch) -> None:
    # Neither in the list that Ollama had just given nor among the loads any more: the second load
    # went ahead, and the first model was pushed out before it had answered. With the real one in
    # the first try (Dec 2026).
    fake, _busy, memory = _beside_a_reply(monkeypatch, vram=8)
    fake.inside.clear()
    fake.gate.clear()
    memory.load("first")
    _until(lambda: fake.asked == ["first"])
    look, waited = memory._ollama.look, []

    def late(*a, **kw):
        answer = look(*a, **kw)
        if threading.current_thread().name == "cagentic-model-load" and not kw and not waited:
            waited.append(True)
            fake.gate.set()
            _until(lambda: memory.turn_of("first") is None)
        return answer

    monkeypatch.setattr(memory._ollama, "look", late)
    memory.load("second")
    _until(lambda: _why(memory, "second") == "reply")
    assert waited and fake.asked == ["first"]
    memory.unload("second")


def test_two_loads_that_messages_wait_for_do_not_wait_for_each_other(monkeypatch) -> None:
    fake, busy, memory = _beside_a_reply(monkeypatch, vram=8)
    fake.inside.clear()
    busy.add("second")
    fake.gate.clear()
    memory.load("first")
    memory.load("second")
    _until(lambda: _why(memory, "second") == "load")
    fake.gate.set()
    _until(lambda: _states(memory).get("first") == "loaded")
    busy.discard("first")
    _until(lambda: _states(memory).get("second") == "loaded")


@pytest.mark.parametrize("asked", [True, False], ids=["a message", "its first letter"])
def test_a_load_that_nobody_waits_for_ends_when_another_is_asked_for(monkeypatch, asked) -> None:
    # A model picked in a second chat, where nothing was asked. Then a message in the first one
    # waited a minute until it was in, and its own model threw it out again (Dec 2026).
    fake, busy, memory = _beside_a_reply(monkeypatch, vram=8)
    fake.inside.clear()
    fake.files.append({"name": "first", "size": 6 * GB})
    fake.gate.clear()
    if not asked:
        busy.clear()
    memory.load("second")
    _until(lambda: fake.asked == ["second"])
    memory.load("first")
    _until(lambda: fake.asked == ["second", "first"])
    assert _states(memory) == {"first": "loading"}
    fake.gate.set()
    _until(lambda: _states(memory) == {"first": "loaded"})


def test_a_load_goes_on_beside_the_one_for_a_message_where_both_fit(monkeypatch) -> None:
    fake, _busy, memory = _beside_a_reply(monkeypatch, vram=24)
    fake.inside.clear()
    fake.files.append({"name": "first", "size": 6 * GB})
    fake.gate.clear()
    memory.load("second")
    _until(lambda: fake.asked == ["second"])
    memory.load("first")
    _until(lambda: fake.asked == ["second", "first"])
    fake.gate.set()
    _until(lambda: _states(memory) == {"first": "loaded", "second": "loaded"})


def test_cancel_ends_a_load_at_once() -> None:
    # It used to be only noted: Ollama went on loading for minutes, and nothing else could load.
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("big")
    _until(lambda: fake.asked == ["big"])
    memory.unload("big")
    assert _states(memory) == {}
    _until(lambda: not _loading_threads())
    assert fake.inside == {} and _states(memory) == {}
    fake.gate.set()
    memory.load("big")  # and a second try is an ordinary load
    _until(lambda: _states(memory) == {"big": "loaded"})


@pytest.mark.parametrize("everything", [False, True], ids=["Cancel", "Unload all"])
def test_cancel_as_the_load_ends_leaves_nothing_in_memory(everything) -> None:
    # Ollama was done, its answer still on the way: the model stayed, and 36 GB with it. The same
    # with Load on a model that was in memory already, which takes Ollama a moment to say.
    class Done(FakeOllama):
        def load(self, model: str, call: Call | None = None) -> None:
            super().load(model)
            assert call is not None and call.wait(5)
            raise OllamaError("Loading was cancelled.")

    fake = Done()
    memory = ModelMemory(lambda: fake)
    memory.status()
    memory.load("big")
    _until(lambda: "big" in fake.inside)
    memory.unload_all() if everything else memory.unload("big")
    _until(lambda: not _loading_threads())
    _until(lambda: fake.inside == {} and _states(memory) == {})


def test_cancel_and_then_load_again_as_the_load_ends_keeps_the_model(monkeypatch) -> None:
    class Done(FakeOllama):
        def load(self, model: str, call: Call | None = None) -> None:
            super().load(model)
            if len(self.asked) == 1:
                assert call is not None and call.wait(5)
                raise OllamaError("Loading was cancelled.")

    fake, again = Done(), threading.Event()
    memory = ModelMemory(lambda: fake)
    look = memory._inside  # the first load looks whether it left something when the second is over
    monkeypatch.setattr(memory, "_inside", lambda *a, **kw: again.wait(5) and look(*a, **kw))
    memory.load("big")
    _until(lambda: "big" in fake.inside)
    memory.unload("big")
    memory.load("big")
    _until(lambda: _states(memory) == {"big": "loaded"})
    again.set()
    _until(lambda: not _loading_threads())
    assert _states(memory) == {"big": "loaded"} and fake.unloads == []


def test_cancel_before_ollama_was_even_asked() -> None:
    # Making room in the other engine comes first and can take a while.
    fake, room = FakeOllama(), threading.Event()
    memory = ModelMemory(lambda: fake, make_room=lambda hold, _turn: room.wait(5) and None)
    memory.load("big")
    memory.unload("big")
    room.set()
    _until(lambda: not _loading_threads())
    assert fake.asked == [] and _states(memory) == {}


def test_cancel_that_comes_too_late_still_frees_the_model() -> None:
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    load = fake.load

    def slow_answer(model: str, call: Call | None = None) -> None:
        load(model, call)
        memory.unload(model)  # it is in, but the answer hasn't reached us yet

    fake.load = slow_answer  # type: ignore[method-assign]
    memory.load("big")
    _until(lambda: fake.unloads == ["big"])
    _until(lambda: _states(memory) == {})  # "unloading" until Ollama says that it is gone


@pytest.mark.parametrize("shutting_ends_the_read", [True, False], ids=["posix", "windows"])
def test_hanging_up_ends_a_request_on_both_sides(monkeypatch, shutting_ends_the_read) -> None:
    if not shutting_ends_the_read:
        # A thread that is reading there goes on until the server closes its side.
        monkeypatch.setattr(hang_up, "_shut", lambda _socket: None)
    server = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{server.getsockname()[1]}/api/generate"
    call, ended = Call(), threading.Event()

    def ask() -> None:
        with pytest.raises(OllamaError):
            OllamaClient(url.removesuffix("/api/generate")).load("m", call)
        ended.set()

    threading.Thread(target=ask, daemon=True).start()
    conn, _ = server.accept()
    conn.settimeout(5)
    assert conn.recv(4096).startswith(b"POST /api/generate")
    call.hang_up()
    assert ended.wait(2), "the call went on waiting for an answer"
    while conn.recv(4096):  # b"" is how Ollama learns that nobody is waiting any more
        pass
    conn.close()
    with pytest.raises(requests.ConnectionError):
        call.post(url, json={}, timeout=5)  # ended before it began: nothing is sent
    server.settimeout(0.2)
    with pytest.raises(TimeoutError):
        server.accept()
    server.close()


def test_helpers_side_by_side_are_all_asked_again_after_making_way() -> None:
    # They share one call. It remembered in one place for all of them that they had made way: the
    # first one back took that away, and the others failed with a lost connection.
    errand = hang_up.Errand("m", busy=lambda: False)
    made_way, first_is_back, answered = threading.Event(), threading.Event(), []

    def helper(name: str, cut: threading.Event) -> None:
        tries: list[None] = []

        def ask() -> SimpleNamespace:
            tries.append(None)
            if len(tries) == 1:
                assert cut.wait(5)
                raise requests.ConnectionError("the socket was shut down")
            first_is_back.set()
            return SimpleNamespace(content=b"")

        errand._when_free(ask)
        answered.append(name)

    helpers = [
        threading.Thread(target=helper, args=("quick", made_way), daemon=True),
        threading.Thread(target=helper, args=("slow", first_is_back), daemon=True),
    ]
    for thread in helpers:
        thread.start()
    time.sleep(0.05)
    errand.make_way()
    made_way.set()
    for thread in helpers:
        thread.join(5)
    assert answered == ["quick", "slow"]


def test_a_connection_begun_before_making_way_is_ended_and_no_other() -> None:
    errand = hang_up.Errand("m", busy=lambda: False)
    ends = [socket.socketpair() for _ in range(3)]
    try:

        def ask(ours: socket.socket, way: bool) -> SimpleNamespace:
            if way:  # a message comes in while this one is still connecting
                errand.make_way()
            errand.connected(ours)
            if not errand.holds(ours):
                raise requests.ConnectionError("the socket was shut down")
            return SimpleNamespace(content=b"")

        tries = iter([(ends[0][0], True), (ends[1][0], False)])
        errand._when_free(lambda: ask(*next(tries)))
        assert ends[0][1].recv(1) == b""  # Ollama sees that nobody waits for this one any more
        assert errand.holds(ends[1][0]) and not errand.holds(ends[0][0])
        ends[1][1].setblocking(False)
        with pytest.raises(BlockingIOError):
            ends[1][1].recv(1)
    finally:
        for pair in ends:
            for end in pair:
                end.close()


def test_a_failed_load_says_why_and_can_be_retried() -> None:
    fake = FakeOllama()
    fake.load_error = OllamaError("Not enough free memory.")
    memory = ModelMemory(lambda: fake)
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    # Minutes into a load nobody is looking any more: the reason used to be gone after one.
    memory._ops["m"]["since"] -= 1200
    row = memory.status()["models"][0]
    assert row["error"] == "Not enough free memory." and row["since"] == 1200
    memory._ops["m"]["since"] -= 1200
    assert _states(memory) == {}
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    fake.load_error = None
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "loaded"})


def test_a_load_that_shows_what_a_file_is_tells_the_lists(monkeypatch) -> None:
    # The check after a download loads nothing while something is in memory, so a file this Ollama
    # can't run is mostly found out here. The lists went on offering it.
    from cagentic import ollama_support

    fake = FakeOllama()
    told: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        ollama_support, "remember_failure", lambda _client, name, why: told.append((name, why))
    )
    memory = ModelMemory(lambda: fake)
    fake.load_error = ollama_client.ModelLoadError("Ollama can't run this model yet: too new.")
    memory.load("m")
    _until(lambda: told == [("m", "Ollama can't run this model yet: too new.")])
    fake.load_error = ollama_client.ModelMemoryError("This model ran out of memory.")
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"} and not _loading_threads())
    assert len(told) == 1, "that says nothing about the file"
    fake.load_error = None
    memory.load("m")
    _until(lambda: told[1:] == [("m", None)])


def test_a_load_starts_an_ollama_that_went_away() -> None:
    # Its tray app quits, or restarts to update itself. Downloads already brought it back.
    fake, starts = FakeOllama(), []

    def start() -> str:
        starts.append(memory.status()["models"][0]["waits_for"])
        fake.up = True
        return ""

    memory = ModelMemory(lambda: fake, start_ollama=start)
    fake.up = False
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "loaded"})
    assert starts == ["engine"]


def test_a_load_says_why_ollama_could_not_be_started() -> None:
    # "Ollama isn't running. Start it, then try again" was the answer to everything, also where
    # there is no Ollama to start.
    fake, why = FakeOllama(), "Ollama isn't installed on this computer."
    fake.up = False
    memory = ModelMemory(lambda: fake, start_ollama=lambda: why)
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    assert memory.status()["models"][0]["error"] == why
    fake.up = True
    assert _states(memory) == {}, "it is there now, so the sentence is wrong"


def test_an_ollama_that_leaves_again_is_not_started_for_ever() -> None:
    fake, starts = FakeOllama(), []
    fake.up = False
    memory = ModelMemory(lambda: fake, start_ollama=lambda: starts.append(1) or "")
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    assert starts == [1]
    assert memory.status()["models"][0]["error"].startswith("Ollama isn't running")


def test_the_page_hears_that_ollama_is_being_started(monkeypatch) -> None:
    # It read "Ollama is off" beside a button to start it while the app was starting it already.
    fake, starting = FakeOllama(), {"http://localhost:11434"}
    monkeypatch.setattr(desktop, "ollama_is_starting", starting.__contains__)
    fake.up = False
    memory = ModelMemory(lambda: fake)
    status = memory.status()
    assert (status["ollama"], status["available"]) == ("starting", False)
    fake.up = True
    assert memory.status()["ollama"] == "running", "what Ollama says counts for more"
    fake.up = False
    starting.clear()
    assert memory.status()["ollama"] == "stopped"


@pytest.mark.parametrize(
    "host, command, problem",
    [
        ("http://localhost:11434", ["ollama", "serve"], ""),
        ("http://localhost:11434", None, "Ollama isn't installed on this computer."),
        ("http://192.168.1.5:11434", ["ollama", "serve"], "Ollama can't be reached at http://192."),
        ("http://192.168.1.5:11434", None, "Ollama can't be reached at http://192."),
    ],
)
def test_starting_ollama_is_only_offered_where_it_can_help(monkeypatch, host, command, problem):
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: command)
    monkeypatch.setattr("cagentic.ollama_client._FACTS", {})
    fake = FakeOllama()
    fake.host = host
    memory = ModelMemory(lambda: fake)
    assert memory.status()["problem"] == ""
    fake.up = False
    said = memory.status()["problem"]
    assert said.startswith(problem) and bool(said) == bool(problem)


@pytest.mark.parametrize(
    "error, why",
    [
        ("certificate verify failed", "this computer doesn't trust its certificate."),
        ("wrong version number", "it takes no secure connection."),
    ],
)
def test_an_https_address_that_is_refused_is_not_an_ollama_that_hangs(error, why) -> None:
    # "Ollama is open but has stopped answering. If it stays like this, quit it and start it
    # again" stood at the top, "Not answering" in Settings. Only a reply gave the reason.
    fake = FakeOllama()
    fake.host = "https://ollama.example:11434"

    def refused(*_args, **_kwargs) -> Any:
        exc = requests.exceptions.SSLError(error)
        raise ollama_client._no_connection(fake.host, exc) from exc

    fake.loaded_models = fake.load = refused
    status = ModelMemory(lambda: fake).status()
    assert (status["ollama"], status["available"]) == ("stopped", False)
    said = f"Ollama can't be reached at {fake.host}, because {why}"
    assert status["problem"].startswith(said) and "http://" in status["problem"]

    memory = ModelMemory(lambda: fake)
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    # The page has the button for that by these words.
    error = memory.status()["models"][0]["error"]
    assert error.startswith(said) and error.endswith("Check the address in Settings > Models.")
    fake.host = "http://ollama.example:11434"  # corrected
    del fake.loaded_models
    assert _states(memory) == {}


def test_no_ollama_is_only_said_while_there_is_none() -> None:
    fake = FakeOllama()
    fake.up = False
    memory = ModelMemory(lambda: fake)
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    row = memory.status()["models"][0]
    assert row["error"].startswith("Ollama isn't running") and row["waits_for"] == ""
    fake.up = True
    assert _states(memory) == {}
    fake.up, fake.host = False, "http://192.168.1.5:11434"
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    assert "can't be reached at http://192.168.1.5" in memory.status()["models"][0]["error"]


def test_a_connection_cut_during_a_load_is_not_ollama_being_off() -> None:
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake, start_ollama=lambda: pytest.fail("it is running"))
    fake.cuts = 1
    memory.load("m")  # Ollama restarted: the load is simply begun again
    _until(lambda: _states(memory) == {"m": "loaded"})
    memory.unload("m")
    _until(lambda: _states(memory) == {})
    fake.asked.clear()
    fake.cuts = 9
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    error = memory.status()["models"][0]["error"]
    assert "closed the connection" in error and "isn't running" not in error
    assert fake.asked == ["m", "m"]


def test_unload_during_a_reply_happens_when_the_reply_is_over() -> None:
    # One reply is several requests: the chat's name, each step with a tool. Freed between two of
    # them, the model was loaded all over again for the next, which kept it for 30 more minutes.
    fake, busy = FakeOllama(), {"m"}
    memory = ModelMemory(lambda: fake, answering=busy.__contains__)
    fake.inside = {n: {"name": n, "size": 1, "expires_at": _in(1800)} for n in ("m", "idle")}
    began = time.monotonic()
    memory.unload("m")
    assert time.monotonic() - began < 0.5, "the click waited for the reply"
    row = memory.status()["models"][0]
    assert (row["state"], row["waits_for"]) == ("unloading", "reply")
    memory.unload("idle")  # the reply doesn't need this one
    _until(lambda: _states(memory) == {"m": "unloading"})
    time.sleep(0.4)
    assert fake.unloads == ["idle"]
    busy.clear()
    _until(lambda: _states(memory) == {})
    assert fake.unloads == ["idle", "m"]


def test_an_unload_only_claims_a_reply_once_ollama_has_said_yes() -> None:
    # On a busy computer the yes itself took eight seconds, and after three the page said that an
    # answer was being finished. Nobody was writing one.
    fake, may_answer = FakeOllama(), threading.Event()
    memory = ModelMemory(lambda: fake)
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}

    def unload(model: str, timeout: float = 5) -> bool:
        may_answer.wait(5)
        fake.inside[model]["expires_at"] = _in(0)  # another program is still using it
        return True

    fake.unload = unload  # type: ignore[method-assign]
    memory.unload("m")
    op = memory._ops["m"]
    op["since"] -= 60
    assert memory.status()["models"][0]["waits_for"] == ""
    may_answer.set()
    _until(lambda: op.get("agreed"))
    assert memory.status()["models"][0]["waits_for"] == ""
    op["agreed"] -= 4
    assert memory.status()["models"][0]["waits_for"] == "reply"
    fake.inside.clear()
    _until(lambda: _states(memory) == {})


def test_a_reply_that_slips_in_after_the_unload_only_delays_it() -> None:
    fake, busy = FakeOllama(), set()
    memory = ModelMemory(lambda: fake, answering=busy.__contains__)
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}
    fake.replying = True
    memory.unload("m")
    busy.add("m")
    fake.inside["m"]["expires_at"] = _in(1800)
    time.sleep(0.4)
    assert _states(memory) == {"m": "unloading"} and fake.unloads == ["m"]
    fake.replying = False
    busy.clear()
    _until(lambda: _states(memory) == {})
    assert fake.unloads == ["m", "m"]


def test_an_unload_another_program_overruled_is_not_repeated() -> None:
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}
    fake.replying = True
    memory.unload("m")
    assert _states(memory) == {"m": "unloading"}
    fake.inside["m"]["expires_at"] = _in(300)
    _until(lambda: _states(memory) == {"m": "loaded"})
    assert fake.unloads == ["m"]
    assert "Another program" in memory.status()["models"][0]["error"]


def test_load_takes_an_unload_back() -> None:
    fake, busy = FakeOllama(), {"m"}
    memory = ModelMemory(lambda: fake, answering=busy.__contains__)
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}
    memory.unload("m")
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "loaded"})
    busy.clear()
    time.sleep(0.4)
    assert _states(memory) == {"m": "loaded"} and fake.unloads == []


def test_a_load_does_not_overtake_the_unload_before_it() -> None:
    # Ollama stood still for a few seconds. Unload, then Load: it got both at once when it went on
    # and did the unload last, so nothing was in memory and nobody said why.
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}
    fake.awake.clear()
    memory.unload("m")
    _until(lambda: fake.unloads)
    memory.load("m")
    time.sleep(0.2)
    fake.awake.set()
    _until(lambda: not _loading_threads())
    time.sleep(0.1)
    assert _states(memory) == {"m": "loaded"} and fake.asked == ["m"]

    # Cancelled while it waits, it is never asked for.
    fake.awake.clear()
    memory.unload("m")
    _until(lambda: len(fake.unloads) == 2)
    memory.load("m")
    memory.unload("m")
    fake.awake.set()
    _until(lambda: _states(memory) == {})
    assert fake.asked == ["m"]


def test_only_a_reply_by_that_model_holds_up_its_unload(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "Qwen3", tmp_path)
    gw = Gateway(agent, {"gateway": {"port": 19534}}, port=19534)
    with gw._turn_lock:
        # Held for a moment by much else, a delete of this very model among it.
        assert not gw._at_work("qwen3")
        gw._begin_reply(lambda *_: None)
        assert gw._at_work("qwen3:latest") and not gw._at_work("other")
        assert not gw._at_work("magnitude:qwen3")
        # Chosen meanwhile, it answers from the next message on.
        gw._activate_model("other")
        assert gw._at_work("qwen3") and not gw._at_work("other")
        gw._end_reply()
        assert not gw._at_work("qwen3")
    # And one in a chat that isn't open.
    left = gw._open
    gw._begin_reply(lambda *_: None)
    with left.lock:
        gw.new_chat()
        assert gw._open is not left
        assert gw._at_work("other") and not gw._at_work("qwen3")
        gw._end_reply(left)
        assert not gw._at_work("other")


def test_a_slow_ollama_neither_holds_up_the_page_nor_empties_it(monkeypatch) -> None:
    # Every look used to take 5 seconds then, and said that nothing was in memory.
    monkeypatch.setattr(model_memory, "PATIENCE", 0.05)
    fake = FakeOllama()
    fake.inside["big"] = {"name": "big", "size": 36}
    memory = ModelMemory(lambda: fake)
    assert memory.status()["ollama"] == "running"
    fake.awake.clear()
    began = time.monotonic()
    status = memory.status()
    assert status["ollama"] == "slow" and status["available"]
    assert [m["name"] for m in status["models"]] == ["big"]
    memory.unload("big")
    memory.load("other")
    assert _states(memory) == {"big": "unloading", "other": "loading"}
    assert time.monotonic() - began < 2, "a click or a look waited for Ollama"
    fake.awake.set()
    _until(lambda: _states(memory) == {"other": "loaded"})
    assert memory.status()["ollama"] == "running"


def test_ollama_gone_is_not_ollama_slow() -> None:
    fake = FakeOllama()
    fake.inside["big"] = {"name": "big", "size": 36}
    memory = ModelMemory(lambda: fake)
    assert memory.status()["available"]
    fake.up = False
    status = memory.status()
    assert (status["ollama"], status["available"], status["models"]) == ("stopped", False, [])


def test_windows_takes_two_seconds_to_say_that_ollama_is_off(monkeypatch) -> None:
    # Longer than a look waits, so there an Ollama that wasn't running was "slow" for good.
    monkeypatch.setattr(model_memory, "PATIENCE", 0.05)
    fake = FakeOllama()
    fake.up = False
    fake.awake.clear()
    memory = ModelMemory(lambda: fake)
    status = memory.status()
    assert (status["ollama"], status["available"]) == ("slow", False), "nothing is known yet"
    fake.awake.set()
    _until(lambda: not memory._ollama.still_asking())
    fake.awake.clear()
    assert memory.status()["ollama"] == "stopped"
    fake.host = "http://192.168.1.5:11434"
    assert memory.status()["ollama"] == "slow", "that answer was about another address"
    fake.awake.set()


def test_what_one_ollama_has_loaded_is_not_shown_for_another(monkeypatch) -> None:
    # Until the one at the new address answers, only the old one's list is known.
    monkeypatch.setattr(model_memory, "PATIENCE", 0.05)
    fake = FakeOllama()
    fake.inside["big"] = {"name": "big", "size": 36}
    memory = ModelMemory(lambda: fake)
    assert _states(memory) == {"big": "loaded"}
    fake.awake.clear()
    fake.host = "http://192.168.1.5:11434"
    assert _states(memory) == {}
    fake.awake.set()


def test_a_loaded_model_is_never_missing_for_a_moment() -> None:
    # The list asked for just before a load ended doesn't have it yet. A page that got that one
    # saw "loading", nothing, "loaded", and never said that the model was ready.
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    seen: set[str] = set()
    for n in range(20):
        memory.load(f"m{n}")
        while (state := _states(memory).get(f"m{n}")) != "loaded":
            seen.add(str(state))
    assert seen <= {"loading"}


def test_one_question_at_a_time_however_many_ask() -> None:
    gate, asked = threading.Event(), []

    def ask() -> int:
        asked.append(1)
        gate.wait(5)
        return len(asked)

    latest = Latest(ask)
    lookers = [threading.Thread(target=latest.look, args=(5,)) for _ in range(5)]
    for looker in lookers:
        looker.start()
    _until(lambda: bool(asked))
    before = latest.mark()
    assert latest.look(0.05).late
    gate.set()
    for looker in lookers:
        looker.join()
    assert len(asked) <= 2
    # What was asked before something happened doesn't know about it.
    assert latest.look(5, after=before).number > before


def test_a_load_does_not_wait_for_the_list_of_models() -> None:
    # It was asked for the size first, only to show it, and with a slow disk that took seconds.
    fake, listed = FakeOllama(), threading.Event()
    fake.gate.clear()
    fake.list_models_detailed = lambda: listed.wait(5) and [{"name": "big", "size": 24}]  # type: ignore[method-assign]
    memory = ModelMemory(lambda: fake)
    memory.load("big")
    _until(lambda: fake.asked == ["big"])
    assert memory.status()["models"][0]["file_size"] == 0
    listed.set()
    _until(lambda: memory.status()["models"][0]["file_size"] == 24)
    memory.unload("big")


def test_a_load_that_begins_while_the_list_is_made_is_no_error(monkeypatch) -> None:
    # The answer to a click on Load is the list, and Ollama could be asked while that was being made.
    # The page then said that something went wrong, over a model that was loading.
    fake = FakeOllama()
    fake.gate.clear()
    memory, blank = ModelMemory(lambda: fake), model_memory.blank_row

    def slowly(model: str) -> dict:
        until = time.monotonic() + 0.3
        while not fake.asked and time.monotonic() < until:
            time.sleep(0.01)
        return blank(model)

    monkeypatch.setattr(model_memory, "blank_row", slowly)
    memory.load("a")
    assert [m["state"] for m in memory.status()["models"]] == ["loading"]
    fake.gate.set()


def test_a_load_says_how_big_the_model_is_and_what_it_waits_for() -> None:
    # "Loading qwen3.5:35b (24 GB), 40 s so far" instead of "Loading into memory" for minutes.
    fake, room = FakeOllama(), threading.Event()
    fake.gate.clear()
    fake.files = [{"name": "big:latest", "size": 24}, {"name": "next", "size": 5}]
    memory = ModelMemory(
        lambda: fake, make_room=lambda hold, _turn: hold("room") and room.wait(5) and None
    )
    memory.load("big")
    _until(lambda: memory.status()["models"][0]["waits_for"] == "room")
    room.set()
    _until(lambda: fake.asked == ["big"])
    memory.load("next")
    _until(lambda: fake.asked == ["big", "next"])
    memory._ops["big"]["since"] -= 40
    _until(lambda: all(m["file_size"] for m in memory.status()["models"]))
    rows = {m["name"]: m for m in memory.status()["models"]}
    assert (rows["big"]["file_size"], rows["big"]["since"], rows["big"]["waits_for"]) == (
        24,
        40,
        "",
    )
    # Ollama loads one model at a time.
    assert (rows["next"]["file_size"], rows["next"]["waits_for"]) == (5, "load")
    memory.unload("big")
    assert memory.status()["models"][0]["waits_for"] == ""
    fake.gate.set()
    _until(lambda: _states(memory) == {"next": "loaded"})
    assert memory.status()["models"][0]["since"] is None


def test_changed_memory_settings_are_known_to_reload_the_model(monkeypatch) -> None:
    # A 36 GB model reloads for minutes with the next message, and nothing on screen said so.
    monkeypatch.setattr(ollama_client, "_LAST_ASKED", {})
    monkeypatch.setattr(ollama_client, "_FACTS", {})
    longest = {"small:latest": 8192, "big": 262144}

    def show(self, name: str, timeout: float = 5) -> dict:
        info = {"general.architecture": "x", "x.context_length": longest.get(name, 0)}
        return {"model_info": info}

    monkeypatch.setattr(OllamaClient, "_show", show)

    def again(name: str, context: int, **settings) -> bool:
        client = OllamaClient(**{"num_ctx": 32768, **settings})
        return client.loads_again({"name": name, "digest": name, "context_length": context})

    assert not again("big", 32768)
    assert again("big", 65536)  # loaded with a longer one, so it has to go down
    assert again("big", 4096)  # loaded by another program
    assert not again("small:latest", 8192)  # that is all this one can do
    assert not again("unknown", 4096)  # maybe its limit, maybe not: nothing is claimed
    assert not again("big", 0)  # an Ollama too old to say
    # Ollama doesn't tell the other settings, so what we last asked for has to do.
    asked = {"model": "BIG"}
    OllamaClient(num_ctx=32768, load_options={"num_gpu": 20})._apply_keep_alive(asked)
    assert not again("big", 32768, load_options={"num_gpu": 20})
    assert again("big", 32768, load_options={"num_gpu": 30}) and again("big", 32768)
    # And one whose length nobody can tell has shown it, once it was loaded for us.
    OllamaClient(num_ctx=32768)._apply_keep_alive({"model": "unknown"})
    assert not again("unknown", 4096)
    assert ollama_client.known_facts("http://localhost:11434", "unknown")["context"] == 4096


def test_a_setting_changed_during_a_load_is_known_to_need_another_one() -> None:
    # The load goes on with what it was asked for. Whoever put the context length right meanwhile
    # waited minutes for "Loaded", and then as long again for the first reply.
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("big")
    _until(lambda: fake.asked == ["big"])
    assert memory.status()["models"][0]["reload"] is False
    fake.loads_again = lambda m: m["name"] == "big"
    row = memory.status()["models"][0]
    assert (row["state"], row["reload"]) == ("loading", True)
    # One that waits for room hasn't asked for anything yet, so it will ask for what is set then.
    memory._ops["big"]["asked"] = None
    assert memory.status()["models"][0]["reload"] is False
    fake.gate.set()


def test_what_a_model_can_do_is_asked_once(monkeypatch) -> None:
    monkeypatch.setattr(ollama_client, "_FACTS", {})
    asked: list[str] = []
    told = {
        "capabilities": ["completion", "tools"],
        "model_info": {"general.architecture": "x", "x.context_length": 8192},
    }

    class Reply(_Answer):
        def json(self) -> dict:
            return told if asked[-1] == "/api/show" else {"models": listed}

    def answer(url: str, **kw) -> Reply:
        asked.append(url.removeprefix("http://h:1"))
        return Reply()

    monkeypatch.setattr(requests, "get", answer)
    monkeypatch.setattr(requests, "post", answer)
    client = OllamaClient("http://h:1")
    # The list has it all.
    listed = [
        {"name": "New", "capabilities": ["completion"], "details": {"context_length": 4096}},
        {"name": "old:latest", "details": {"family": "llama"}},
    ]
    client.list_models_detailed()
    assert client.facts("new") == {"can": ["completion"], "context": 4096, "asked": False}
    assert asked == ["/api/tags"]
    # An older Ollama only says it about one model at a time.
    assert client.facts("old")["can"] == ["completion", "tools"]
    assert client.facts("old")["context"] == 8192
    client.list_models_detailed()
    assert client.facts("old")["context"] == 8192
    assert asked == ["/api/tags", "/api/show", "/api/tags"]
    # Downloaded again, the same name can be another file.
    listed[0] = {"name": "new", "capabilities": ["completion", "vision"], "details": {}}
    client.list_models_detailed()
    assert "vision" in ollama_client.known_facts("http://h:1", "NEW:latest")["can"]


def test_a_model_nobody_can_describe_is_asked_about_again(monkeypatch) -> None:
    monkeypatch.setattr(ollama_client, "_FACTS", {})
    replies = [_Answer(500), _Answer(200, '{"capabilities": ["vision"]}')]
    monkeypatch.setattr(requests, "post", lambda url, **kw: replies.pop(0))
    client = OllamaClient("http://h:1")
    assert client.facts("m")["can"] is None  # Ollama was only starting
    assert client.facts("m")["can"] == ["vision"]


def test_quitting_can_free_what_this_run_loaded_and_nothing_else(monkeypatch) -> None:
    # Only the chosen model was freed: one used before a switch stayed for half an hour, and one
    # that another program had loaded was thrown out although this app never sent it anything.
    monkeypatch.setattr(ollama_client, "_LAST_ASKED", {})
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Answer(200))
    monkeypatch.setattr(Call, "post", lambda _, url, **kw: _Answer(200))
    here, there = OllamaClient("http://h:1"), OllamaClient("http://h:2")
    here.load("Qwen3:latest")
    here.short_answer("hf.co/A/B:Q4", "name this")
    there.load("qwen3")
    here.load_check("just-downloaded")  # gone by itself, and nobody has asked it anything
    asked = [("http://h:1", "qwen3"), ("http://h:1", "hf.co/a/b:q4"), ("http://h:2", "qwen3")]
    assert ollama_client.models_asked_for() == asked
    assert here.unload("qwen3")
    assert ollama_client.models_asked_for() == asked[1:]
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Answer(500))
    assert not here.unload("hf.co/A/B:Q4")
    assert ollama_client.models_asked_for() == asked[1:]


@pytest.mark.parametrize(
    ("keep", "stays"), [("30m", False), (0, False), ("-0s", False), (-1, True), ("-1m", True)]
)
def test_kept_until_ollama_quits_is_not_freed_when_cagentic_does(monkeypatch, keep, stays) -> None:
    # That is what the choice in Tuning is called, and every quit freed the model all the same: a
    # 36 GB one was loaded from the disk again at each start.
    monkeypatch.setattr(ollama_client, "_LAST_ASKED", {})
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Answer(200))
    client = OllamaClient("http://h:1", keep_alive=keep)
    client.short_answer("m", "name this")
    assert ollama_client.models_asked_for() == ([] if stays else [("http://h:1", "m")])
    client.keep_alive = "5m"  # chosen later: the next message asks for that
    client.short_answer("m", "name this")
    assert ollama_client.models_asked_for() == [("http://h:1", "m")]
    client.keep_alive = -1
    client.short_answer("m", "name this")
    client.unload("m")
    client.keep_alive = "5m"
    client.short_answer("m", "name this")
    assert ollama_client.models_asked_for() == [("http://h:1", "m")]


def test_every_way_to_write_a_name_is_the_same_model() -> None:
    key = model_memory.model_key
    assert len({key(n) for n in ("qwen3", "Qwen3:latest", "library/qwen3")}) == 1
    assert key("registry.ollama.ai/library/qwen3:latest") == "qwen3"
    assert key("https://hf.co/A/B-GGUF:Q4_K_M") == key("hf.co/a/b-gguf:q4_k_m")
    assert len({key(n) for n in ("qwen3:8b", "someone/qwen3", "hf.co/library/qwen3")}) == 3


def test_latest_is_the_same_model() -> None:
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("qwen3")
    fake.inside["qwen3:latest"] = {"name": "qwen3:latest", "size": 1}
    assert len(memory.status()["models"]) == 1
    fake.gate.set()


def test_unload_all_and_ollama_being_down() -> None:
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    fake.inside = {n: {"name": n, "size": 1} for n in ("a", "b")}
    memory.unload_all()
    assert sorted(fake.unloads) == ["a", "b"]
    _until(lambda: _states(memory) == {})
    fake.up = False
    assert memory.status()["available"] is False
    memory.unload("a")  # nothing is in the memory of an Ollama that isn't running
    _until(lambda: _states(memory) == {})


def test_an_unload_is_judged_by_what_is_loaded_not_by_its_answer() -> None:
    # On a busy computer Ollama frees the model and answers a minute later. "Ollama didn't unload
    # the model. Check that it is running" was said about one that was gone.
    fake, answered = FakeOllama(), threading.Event()
    memory = ModelMemory(lambda: fake)
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}

    def unload(model: str, timeout: float = 5) -> bool:
        fake.inside.pop(model)
        answered.wait(5)
        return False

    fake.unload = unload  # type: ignore[method-assign]
    began = time.monotonic()
    memory.unload("m")
    assert time.monotonic() - began < 0.1, "the click waited for Ollama"
    _until(lambda: fake.inside == {})
    assert _states(memory) == {"m": "unloading"}
    answered.set()
    _until(lambda: _states(memory) == {})


def test_an_unload_that_fails_is_said_on_the_row_until_the_next_try() -> None:
    # The reason was only told to a click that was still waiting, so after one second nobody
    # heard it: "Unloading…", and the model was simply there again.
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    fake.inside = {n: {"name": n, "size": 1, "expires_at": _in(1800)} for n in ("m", "n")}
    works = fake.unload
    fake.unload = lambda model, timeout=5: False  # type: ignore[method-assign]
    memory.unload("m")
    _until(lambda: _states(memory)["m"] == "loaded")
    rows = {row["name"]: row for row in memory.status()["models"]}
    assert "didn't free" in rows["m"]["error"] and rows["n"]["error"] == ""
    fake.unload = works  # type: ignore[method-assign]
    memory.unload("m")
    _until(lambda: _states(memory) == {"n": "loaded"})
    memory.load("m")
    _until(lambda: _states(memory) == {"n": "loaded", "m": "loaded"})
    assert all(row["error"] == "" for row in memory.status()["models"])


def test_a_click_is_answered_without_waiting_for_ollama(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    fake = FakeOllama()
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": _in(1800)}
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "m", tmp_path)
    gw = Gateway(agent, {"gateway": {"port": 19533}}, port=19533)
    monkeypatch.setattr(gw.model_memory, "_client", lambda: fake)
    assert gw.memory_status()["ollama"] == "running"
    fake.awake.clear(), fake.gate.clear()  # nor is a load over at once, or it has to be freed
    began = time.monotonic()
    freed, _ = gw.unload_model("m")
    loading, _ = gw.load_model("big")
    all_freed, _ = gw.unload_model("", everything=True)
    assert time.monotonic() - began < 0.3, "a click waited for Ollama"
    states = [{m["name"]: m["state"] for m in r["models"]} for r in (freed, loading, all_freed)]
    assert states == [{"m": "unloading"}, {"m": "unloading", "big": "loading"}, {"m": "unloading"}]
    assert freed["ollama"] == "running", "it was not asked, so nothing is known against it"
    fake.awake.set()


@pytest.mark.parametrize(
    ("ends", "expected"),
    [
        (datetime.now(timezone.utc) + timedelta(days=365 * 200), None),
        (datetime.now(timezone.utc) - timedelta(seconds=5), 0),
    ],
)
def test_how_long_a_model_stays(ends, expected) -> None:
    fake = FakeOllama()
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": ends.isoformat()}
    assert ModelMemory(lambda: fake).status()["models"][0]["expires_in"] == expected


def test_ollamas_nanosecond_times_are_read_on_every_python() -> None:
    fake = FakeOllama()
    ends = (datetime.now(timezone.utc) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": f"{ends}.1234567Z"}
    assert 1700 < ModelMemory(lambda: fake).status()["models"][0]["expires_in"] <= 1800


class _Answer:
    def __init__(self, status: int = 200, text: str = "{}") -> None:
        self.status_code, self.text = status, text
        self.headers: dict[str, str] = {}

    def json(self) -> dict:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        pass

    def __enter__(self) -> _Answer:
        return self

    def __exit__(self, *_exc) -> None:
        pass


def _kept(keep) -> tuple[object, list[str]]:
    client, payload = OllamaClient("http://h:1", keep_alive=keep), {"model": "m"}
    client._apply_keep_alive(payload)
    return payload.get("keep_alive"), ollama_client.used_briefly("http://h:1")


@pytest.mark.parametrize("keep", [0, 0.0, "0", "0s", "0m", "0.0s", "0h0m"])
def test_unload_right_away_is_about_the_reply_not_each_request(keep) -> None:
    # One reply is several requests: the chat's name, each step with a tool. With 0 in each, a
    # 36 GB model was loaded from disk again for every one of them.
    stay, used = _kept(keep)
    assert stay == ollama_client.BRIEF_STAY and used == ["m"]
    alone = OllamaClient("http://h:1", keep_alive=keep).for_one_request()
    payload = {"model": "m"}
    alone._apply_keep_alive(payload)
    assert payload["keep_alive"] == 0 and ollama_client.used_briefly("http://h:1") == []


def test_a_chats_name_does_not_keep_a_model_that_should_go(monkeypatch) -> None:
    # The name has a request of its own, and that one asked for 30 minutes whatever was set: a
    # Stop while a new chat was being named left the model there for as long.
    sent: list[dict] = []

    def post(url, json=None, **_kwargs):
        if url.endswith("/api/chat"):
            sent.append(json)
        return _Answer()

    monkeypatch.setattr(requests, "post", post)
    client = OllamaClient("http://h:1", keep_alive=0)
    client.short_answer("m", "name this")
    assert sent[0]["keep_alive"] == ollama_client.BRIEF_STAY
    assert ollama_client.used_briefly("http://h:1") == ["m"]
    client.for_one_request().short_answer("m", "name an old chat")
    assert sent[1]["keep_alive"] == 0 and ollama_client.used_briefly("http://h:1") == []


@pytest.mark.parametrize("keep", ["30m", "1.5h", -1, "-1m", 90, 0.5, None])
def test_other_stays_are_sent_as_they_are(keep) -> None:
    assert _kept(keep) == (keep, [])


@pytest.mark.parametrize("keep", ["300", "1d", "soon", "", " 5m"])
def test_a_stay_ollama_cannot_read_does_not_fail_every_message(keep) -> None:
    # Only a hand-written config.json can hold one; Settings shows the default for it.
    assert _kept(keep) == ("30m", [])


def test_unload_right_away_frees_the_model_when_the_reply_ends() -> None:
    fake, busy = FakeOllama(), {"m"}
    memory = ModelMemory(lambda: fake, answering=busy.__contains__)
    fake.inside = {n: {"name": n, "size": 1, "expires_at": _in(300)} for n in ("m", "other")}
    memory.reply_over()
    assert _states(memory) == {"m": "loaded", "other": "loaded"}
    ollama_client._BRIEFLY_USED.add((fake.host, "m"))
    memory.reply_over()
    time.sleep(0.4)
    assert fake.unloads == []
    busy.clear()
    _until(lambda: _states(memory) == {"other": "loaded"})


def test_every_kind_of_reply_says_when_it_is_over(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    from cagentic import routine_agent, sessions

    agent = Agent(OllamaClient("http://127.0.0.1:1"), "m", tmp_path)
    gw = Gateway(agent, {"gateway": {"port": 19535}}, port=19535)
    over: list[str] = []
    monkeypatch.setattr(gw.model_memory, "reply_over", lambda: over.append(gw.engine.model))
    monkeypatch.setattr(type(gw.engine), "submit_message", lambda *a, **k: iter(()))
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda *a, **k: [{"name": "m"}])
    gw.run_turn("hi", lambda *a: None)
    assert len(over) == 1
    gw.engine.messages.append({"role": "user", "content": "hi"})
    gw.edit_and_resend(0, "hello", lambda *a: None)
    assert len(over) == 2
    saved = sessions.make("m")
    saved["messages"] = [{"role": "user", "content": "hello"}]
    sessions.save(saved)
    gw.run_session_turn(saved["id"], "hi", lambda *a: None)
    assert len(over) == 3
    monkeypatch.setattr(
        routine_agent, "run_routine", lambda *a, **k: routine_agent.RoutineRun("ok")
    )
    gw._run_proactive_routine({"name": "Morning", "prompt": "plan", "asked": True})
    assert len(over) == 4


@pytest.mark.parametrize(("keep", "sent"), [("1h", "1h"), (0, "30m"), ("0", "30m"), (-1, -1)])
def test_a_load_sends_the_options_a_message_sends(monkeypatch, keep, sent) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(Call, "post", lambda _, url, **kw: calls.append(kw["json"]) or _Answer())
    OllamaClient(num_ctx=4096, keep_alive=keep, load_options={"num_gpu": 20}).load("m")
    assert calls[0]["options"] == {"num_ctx": 4096, "num_gpu": 20}
    assert calls[0]["keep_alive"] == sent
    assert "prompt" not in calls[0]


def _refusal(text: str) -> str:
    return json.dumps({"error": text})


# Ollama's own words, as 0.40.25 sends them (the first ones are an older version's).
_REFUSALS = [
    (
        500,
        "model requires more system memory (62.1 GiB) than is available (31.9 GiB)",
        "no_memory",
        "This model ran out of memory: it needs 62.1 GB and 31.9 GB is free. ",
    ),
    (  # a whole number of GB has no ".0"
        500,
        "model requires more system memory (41.0 GiB) than is available (12.0 GiB)",
        "no_memory",
        "This model ran out of memory: it needs 41 GB and 12 GB is free. ",
    ),
    (
        500,
        "llama-server process has terminated: exit status 1: ggml_aligned_malloc: insufficient "
        "memory (attempted to allocate 4480.00 MB)\nllama_init_from_model: failed to initialize "
        "the context: failed to allocate buffer for kv cache",
        "no_memory",
        "This model ran out of memory: its context length alone needs 4.4 GB, and that much "
        "isn't free. ",
    ),
    (
        500,
        "llama-server process has terminated: exit status 1: ggml_aligned_malloc: insufficient "
        "memory (attempted to allocate 121.96 MB)\nerror loading model: unable to allocate CPU "
        "buffer",
        "no_memory",
        "This model ran out of memory. ",
    ),
    (404, "model 'm' not found", "not_installed", '"m" isn\'t installed. '),
    (
        400,
        '"m" does not support generate',
        "cant_run",
        "This model isn't made for chatting, only for things like searching text. ",
    ),
    (
        500,
        'read GGUF metadata "C:\\\\Users\\\\M\\\\.ollama\\\\models\\\\blobs\\\\sha256-80605c2984a83c24596d48272'
        '04109fbc922ca235afd7d35e5afb02b00419b65": unsupported tensor "blk.8.ffn_down.weight" '
        "offset+size exceeds file size",
        "cant_run",
        "Ollama can't open this model, because its file isn't complete. ",
    ),
    (
        500,
        'read GGUF metadata "/x/oom/models/blobs/sha256-ad7facb2586fc6e966c004d7d1d16b024f5805ff7c'
        'b47c7a85dabd8b48892ca7": unsupported file type [60 104 116 109]',
        "cant_run",
        "Ollama can't open this model, because its file isn't a model. ",
    ),
    (
        500,
        'read GGUF metadata "/x/blobs/sha256-d958beec6ae20cf1ff47024da2e3a01753584f090cea77158fee'
        'b8c2cbfd1085": error reading GGUF item 24: string length 216193 exceeds maximum 16777216',
        "cant_run",
        "Ollama can't open this model, because its file is damaged. ",
    ),
    (  # a Q4_0_4_4 file
        500,
        'read GGUF metadata "/m/blobs/sha256-ad7facb2586fc6e966c004d7": unsupported tensor '
        '"blk.0.ffn_down.weight" size overflows',
        "cant_run",
        "Ollama can't run this model yet: it can't read this file (unsupported tensor ",
    ),
    (500, "something odd", "other", "Ollama ran into a problem (something odd). "),
]


@pytest.mark.parametrize(("status", "said", "code", "words"), _REFUSALS)
def test_a_load_ends_in_the_same_words_and_code_as_a_message(
    monkeypatch, status, said, code, words
) -> None:
    # The button on the page goes by the code. A load by click had none for a missing model, one
    # that didn't fit was called a broken file, and a broken file was named by path and checksum.
    answer = _Answer(status, _refusal(said))
    monkeypatch.setattr(Call, "post", lambda _, url, **kw: answer)
    monkeypatch.setattr(requests, "post", lambda url, **kw: answer)
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **kw: [])
    ways = {
        "load": lambda c: c.load("m"),
        "message": lambda c: list(c.chat_stream("m", [])),
        "title": lambda c: c.short_answer("m", "name this"),
        "whole": lambda c: c.chat("m", []),
    }
    errors = {}
    for way, ask in ways.items():
        with pytest.raises(OllamaError) as failed:
            ask(OllamaClient("http://h:1"))
        errors[way] = (str(failed.value), failed.value.code)
    assert len(set(errors.values())) == 1, errors
    text, found = errors["load"]
    assert found == code and text.startswith(words)
    assert "sha256" not in text and "\\" not in text


@pytest.mark.parametrize(
    ("inside", "advice"),
    [
        (["m:latest"], "Lower the context length in Settings > Tuning, or use a smaller model."),
        (["m:latest", "n"], "Unload other models, lower the context length"),
        (None, "Unload other models, lower the context length"),  # it doesn't say
    ],
)
def test_unloading_others_is_only_advised_when_there_are_others(
    monkeypatch, inside, advice
) -> None:
    def loaded(_self, strict=False, **kw):
        if inside is None and strict:
            raise OllamaError("no answer")
        return [{"name": name} for name in inside or []]

    monkeypatch.setattr(OllamaClient, "loaded_models", loaded)
    answer = _Answer(500, _refusal(_REFUSALS[0][1]))
    monkeypatch.setattr(Call, "post", lambda _, url, **kw: answer)
    with pytest.raises(OllamaError) as failed:
        OllamaClient("http://h:1").load("m")
    assert f"31.9 GB is free. {advice}" in str(failed.value)


def test_a_model_made_for_something_else_is_called_what_it_is(monkeypatch) -> None:
    answer = _Answer(400, _refusal('"m" does not support chat'))
    monkeypatch.setattr(requests, "post", lambda url, **kw: answer)
    client = OllamaClient("http://h:1")
    monkeypatch.setattr(client, "facts", lambda _model, **kw: {"can": ["embedding"], "context": 0})
    with pytest.raises(OllamaError, match="only makes embeddings"):
        client.chat("m", [])


GB = hardware.GB


@pytest.mark.parametrize(
    ("computer", "size", "said", "host", "on_the_processor"),
    [
        # Without a card: what Ollama 0.40.25 says of SmolLM2 135M there. It was called 86%.
        (hardware.Hardware(ram=16 * GB), 374131915, 53802434, "http://localhost:1", 100),
        (hardware.Hardware(ram=64 * GB, vram=16 * GB), 32 * GB, 30 * GB, "http://localhost:1", 50),
        (hardware.Hardware(ram=64 * GB, vram=16 * GB), 32 * GB, 8 * GB, "http://localhost:1", 75),
        (hardware.Hardware(ram=64 * GB, vram=16 * GB), 8 * GB, 8 * GB, "http://localhost:1", 0),
        # Nothing is known about the card there, so what Ollama says stays.
        (hardware.Hardware(ram=16 * GB), 374131915, 53802434, "http://192.168.1.9:1", 86),
        (hardware.Hardware(ram=16 * GB, unread=True), 374131915, 53802434, "http://[::1]:1", 86),
        (hardware.Hardware(ram=16 * GB, unified=True), 10, 10, "http://localhost:1", 0),
        # Graphics inside the processor, which Ollama was told to use.
        (hardware.Hardware(ram=16 * GB), 10, 10, "http://localhost:1", 0),
    ],
)
def test_no_more_of_a_model_is_on_the_card_than_the_card_holds(
    monkeypatch, computer, size, said, host, on_the_processor
) -> None:
    # Ollama counts weights it rewrote for the processor among those on the graphics card.
    monkeypatch.setattr(hardware, "detect", lambda: computer)
    told = {"models": [{"name": "m", "size": size, "size_vram": said}]}
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Answer(200, json.dumps(told)))
    client = OllamaClient(host)
    assert ModelMemory(lambda: client).status()["models"][0]["cpu_percent"] == on_the_processor
    assert round(client.model_vram_status("m")["cpu_percent"]) == on_the_processor


@pytest.mark.parametrize("give_up_after, minutes", [(60, 30), (1800, 30), (7200, 120)])
def test_a_load_without_an_end_is_not_called_a_request(give_up_after, minutes) -> None:
    # "Give up after" counts for a load as well when it is longer: a model on a slow disk was given
    # up after half an hour whatever was set. Shorter, it is meant for a reply that hangs.
    class Silent(Call):
        def post(self, url, **kwargs):
            assert kwargs["timeout"][1] == minutes * 60
            raise requests.ReadTimeout("Read timed out")

    with pytest.raises(OllamaError) as failed:
        OllamaClient("http://h:1", read_timeout=give_up_after).load("m", Silent())
    assert str(failed.value) == (
        f"Ollama was still loading this model after {minutes} minutes, so Cagentic stopped "
        "waiting. Restart Ollama, then try again."
    )


def test_the_routes_need_the_token_and_refuse_cloud_models(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    fake = FakeOllama()
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "qwen3:8b", tmp_path)
    gw = Gateway(agent, {"gateway": {"port": 19533}}, port=19533)
    monkeypatch.setattr(gw.model_memory, "_client", lambda: fake)
    for cloud in ("openai:gpt-4o", "gpt-oss:120b-cloud"):
        assert gw.load_model(cloud)[1] == 400
    assert gw.load_model("../x")[1] == 400
    assert gw.start()
    try:
        base = f"http://127.0.0.1:{gw.port}/api/models"
        assert requests.get(f"{base}/loaded", timeout=5).status_code in (401, 403)
        headers = {"X-Cagentic-Token": gw.token}
        r = requests.post(f"{base}/load", json={"model": "m"}, headers=headers, timeout=5)
        assert r.status_code == 200
        _until(lambda: _states(gw.model_memory) == {"m": "loaded"})
        r = requests.post(f"{base}/unload", json={"all": True}, headers=headers, timeout=5)
        assert r.status_code == 200
        _until(lambda: _states(gw.model_memory) == {})
    finally:
        gw.stop()
