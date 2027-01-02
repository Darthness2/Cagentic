"""A real gateway with a scripted model, for the iPhone app's tests on a Mac.

    python iOS/tests/gateway.py <file> [<another address of this computer> ...]

writes the link behind the QR code into <file> and runs until it is stopped. Everything it keeps
is in a folder of its own.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
home = Path(tempfile.mkdtemp(prefix="cagentic-ios-"))
workspace = home / "work"
workspace.mkdir()
(workspace / "notes.txt").write_text("one\ntwo\n")
os.environ |= {
    "XDG_CONFIG_HOME": str(home / "config"),
    "CAGENTIC_WORKSPACE_ROOTS": str(workspace),
    "OLLAMA_HOST": "http://127.0.0.1:1",  # not one that this computer may run
}


class ScriptedClient:
    """Writes a file when it is asked to, and otherwise says hello."""

    def list_models(self):
        return [{"name": "test-model"}]

    def _reply(self, messages):
        asked = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), "")
        if messages and messages[-1].get("role") == "tool":
            denied = "ERROR" in str(messages[-1].get("content"))
            said = "Then I leave it." if denied else "Wrote hello.txt."
            return {"role": "assistant", "content": said}
        if "write the file" in str(asked):
            call = {"name": "write_file", "arguments": {"path": "hello.txt", "content": "hi\n"}}
            return {"role": "assistant", "content": "", "tool_calls": [{"function": call}]}
        return {
            "role": "assistant",
            "thinking": "They say hello. I say it back.",
            "content": "Hello from the fake model.",
        }

    def chat(self, model=None, messages=(), **_k):
        if messages and "short title" in str(messages[-1].get("content")):
            return {"content": "Greeting the fake model"}
        reply = self._reply(messages)
        return {"message": reply, "content": reply["content"]}

    def chat_stream(self, model=None, messages=(), **_k):
        yield self._reply(messages)["content"]

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        reply = self._reply(messages)
        for kind, text in (("thinking", reply.get("thinking", "")), ("delta", reply["content"])):
            for at in range(0, len(text), 7):
                yield kind, text[at : at + 7]
                time.sleep(0.03)
        counts = {"eval_count": 5, "prompt_eval_count": 5, "total_duration_ns": 1}
        yield "done", {"message": reply, **counts}


def main(target: Path) -> None:
    from cagentic import gateway
    from cagentic.agent import Agent

    gateway._warm_model_cache = lambda _config: None
    # The code is good for two minutes, and building the app can take longer than that.
    gateway.Gateway.PAIR_WINDOW_SECONDS = 3600
    agent = Agent(ScriptedClient(), "test-model", workspace, stream=True)
    gw = gateway.Gateway(agent, {"gateway": {"port": 8790, "phone_app": True}}, port=8790)
    assert gw.start()
    while not gw.phone_app.port:
        assert not gw.phone_app.problem, gw.phone_app.problem
        time.sleep(0.1)
    link = gw.begin_pairing()["link"]
    # An address from Tailscale's range, where the workflow gave this Mac one.
    link += "".join(f"&a={address}" for address in sys.argv[2:])
    target.write_text(link)
    print(link, flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
