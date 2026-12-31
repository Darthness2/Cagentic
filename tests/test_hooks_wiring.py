"""Lifecycle hooks, from config.json to the agent loop.

`hooks.py` was written in full — six events, the exit-code contract, a
`describe()` for a `/hooks` command — and then never called from anywhere. It
had zero call sites in the package. These tests cover the wiring rather than the
module: that each event fires from the right place, that a deny actually stops
the thing it is denying, and that a broken hook cannot take the agent down with
it.

The exit-code contract under test:

    0   allow, stdout offered to the model as context
    1   allow, stdout offered as a warning
    2   deny  (stderr shown; the call or prompt is blocked)
    anything else / timeout / crash -> allow, because a hook must never be the
    reason the agent stops working.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from cagentic import hooks
from cagentic.engine import StreamingToolExecutor
from cagentic.permissions import auto_deny_resolver
from cagentic.state import AppState


def script(tmp_path: Path, name: str, body: str) -> str:
    """A hook handler, written as a python script so it runs on any platform."""
    path = tmp_path / f"{name}.py"
    path.write_text(body)
    return f'"{sys.executable}" "{path}"'


ALLOW = "import sys; sys.stdin.read(); sys.exit(0)"
ALLOW_WITH_CONTEXT = "import sys; sys.stdin.read(); print('extra context'); sys.exit(0)"
WARN = "import sys; sys.stdin.read(); print('a warning'); sys.exit(1)"
DENY = "import sys; sys.stdin.read(); print('not allowed', file=sys.stderr); sys.exit(2)"
CRASH = "import sys; raise SystemExit(99)"
EXPLODE = "import sys; sys.exit(int('boom'))"


class _Engine:
    _read_cache: dict = {}

    def __init__(self, cfg):
        self.config = cfg


def executor(tmp_path: Path, cfg: dict, **state_kw) -> StreamingToolExecutor:
    state = AppState(workspace=tmp_path, home=tmp_path, yolo=True, **state_kw)
    return StreamingToolExecutor(state=state, resolver=auto_deny_resolver, engine=_Engine(cfg))


def run(ex: StreamingToolExecutor, call) -> list:
    return list(ex._run_one(call))


def results(events) -> list:
    return [e for e in events if e.kind == "tool_result"]


@pytest.fixture()
def sample(tmp_path: Path) -> Path:
    p = tmp_path / "a.txt"
    p.write_text("hello\n")
    return p


# ------------------------------------------------------------- PreToolUse --


def test_a_denying_hook_blocks_the_call(tmp_path, sample):
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "deny", DENY)}]}}
    events = run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool"))

    denied = [e for e in events if e.kind == "tool_denied"]
    assert denied, "a blocked call should say so"
    assert "not allowed" in denied[0].data["reason"]

    (result,) = results(events)
    assert result.data["ok"] is False
    assert "blocked by hook" in result.data["result"]


def test_a_blocked_call_still_produces_exactly_one_result(tmp_path, sample):
    """Both providers 400 on an unanswered tool call, so a block is not an
    excuse to skip the result — see _record_unrun_call for the same duty."""
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "deny", DENY)}]}}
    events = run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool"))
    assert len(results(events)) == 1


def test_a_denying_hook_beats_yolo(tmp_path, sample):
    """The executor runs in yolo here. A deterministic tripwire that an
    approval mode could switch off would not be worth configuring."""
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "deny", DENY)}]}}
    ex = executor(tmp_path, cfg)
    assert ex.state.yolo is True
    assert results(run(ex, ("read_file", {"path": "a.txt"}, "tool")))[0].data["ok"] is False


def test_an_allowing_hook_leaves_the_call_alone(tmp_path, sample):
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "ok", ALLOW)}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True
    assert "hello" in result.data["result"]


def test_hook_stdout_reaches_the_model(tmp_path, sample):
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "ctx", ALLOW_WITH_CONTEXT)}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True
    assert "extra context" in result.data["result"]


def test_a_warning_hook_allows_but_annotates(tmp_path, sample):
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "warn", WARN)}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True
    assert "hook warning" in result.data["result"]
    assert "a warning" in result.data["result"]


@pytest.mark.parametrize("body", [CRASH, EXPLODE])
def test_a_broken_hook_never_breaks_the_agent(tmp_path, sample, body):
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "bad", body)}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True, "a failing hook must fail open"


def test_a_missing_command_fails_open(tmp_path, sample):
    cfg = {"hooks": {"PreToolUse": [{"command": "definitely-not-a-real-command-xyz"}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True


def test_a_hanging_hook_times_out_and_allows(tmp_path, sample):
    slow = script(tmp_path, "slow", "import sys, time; sys.stdin.read(); time.sleep(30)")
    cfg = {"hooks": {"PreToolUse": [{"command": slow, "timeout": 0.5}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True


def test_no_hooks_configured_changes_nothing(tmp_path, sample):
    (result,) = results(run(executor(tmp_path, {}), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True
    assert "hook" not in result.data["result"]


# ------------------------------------------------------------ PostToolUse --


def test_post_tool_use_receives_the_result(tmp_path, sample):
    log = tmp_path / "audit.log"
    body = f"import sys, json, pathlib; pathlib.Path({str(log)!r}).write_text(sys.stdin.read())"
    cfg = {"hooks": {"PostToolUse": [{"command": script(tmp_path, "audit", body)}]}}
    run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool"))

    payload = json.loads(log.read_text())
    assert payload["tool"] == "read_file"
    assert "hello" in payload["result"]


def test_post_tool_use_cannot_block(tmp_path, sample):
    """Only the gating events gate; a non-zero exit here is informational."""
    cfg = {"hooks": {"PostToolUse": [{"command": script(tmp_path, "deny", DENY)}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True


def test_what_a_linter_finds_after_an_edit_reaches_the_model(tmp_path, sample):
    """Exit code 2, as in Claude Code. The tool has run, so nothing is refused."""
    cfg = {"hooks": {"PostToolUse": [{"command": script(tmp_path, "lint", DENY)}]}}
    (result,) = results(run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool")))
    assert result.data["ok"] is True
    assert result.data["result"].endswith("\n[hook] not allowed")


# ------------------------------------------------ hooks written for Claude Code --


def theirs(matcher: str, command: str) -> dict:
    group = {"matcher": matcher, "hooks": [{"type": "command", "command": command}]}
    return {"hooks": {"PreToolUse": [group]}}


@pytest.mark.parametrize(
    "matcher, tool, args, asked",
    [
        ("Bash", "run_bash", {"command": "ls"}, True),
        ("Bash", "read_file", {"path": "a.txt"}, False),
        ("Edit|Write", "replace_lines", {"path": "a.txt"}, True),
        ("Edit | MultiEdit", "multi_edit", {"path": "a.txt"}, True),
        ("write_file", "write_file", {"path": "a.txt"}, True),
        ("", "read_file", {"path": "a.txt"}, True),
        ("*", "read_file", {"path": "a.txt"}, True),
        ("mcp__notes__.*", "mcp_call", {"server": "notes", "tool": "add"}, True),
        ("mcp__notes__.*", "mcp_call", {"server": "mail", "tool": "send"}, False),
        ("Bash(", "run_bash", {"command": "ls"}, True),  # not a pattern: better once too often
    ],
)
def test_a_hook_copied_from_claude_code_is_asked(tmp_path, matcher, tool, args, asked):
    """A group with a matcher was skipped without a word: the guard was never asked."""
    cfg = theirs(matcher, script(tmp_path, "deny", DENY))
    payload = {"event": "PreToolUse", "tool": tool, "args": args, "workspace": str(tmp_path)}
    verdict, _why = hooks.decision("PreToolUse", payload, cfg)
    assert verdict == ("deny" if asked else "allow")


def test_a_script_written_for_claude_code_finds_its_fields(tmp_path):
    body = "import sys; print(sys.stdin.read(), file=sys.stderr); sys.exit(2)"
    cfg = theirs("Write", script(tmp_path, "echo", body))
    args = {"path": "sub/a.txt", "content": "x"}
    payload = {
        "event": "PreToolUse",
        "tool": "write_file",
        "args": args,
        "workspace": str(tmp_path),
    }
    told = json.loads(hooks.decision("PreToolUse", payload, cfg)[1])
    assert told["hook_event_name"] == "PreToolUse" and told["tool_name"] == "Write"
    assert told["cwd"] == str(tmp_path)
    assert told["tool_input"]["content"] == "x"
    assert Path(told["tool_input"]["file_path"]) == tmp_path / "sub" / "a.txt"
    assert (told["tool"], told["args"]) == ("write_file", args)  # ours stay


def test_a_guard_hears_where_a_path_leads(tmp_path):
    """One for ~/.ssh was told of a file in the project, in a folder called "~"."""
    payload = {"args": {"path": "~/.ssh/id_rsa"}, "workspace": str(tmp_path)}
    told = json.loads(hooks._told("PreToolUse", payload, ["Read", "read_file"]))
    assert Path(told["tool_input"]["file_path"]) == Path.home() / ".ssh" / "id_rsa"
    assert told["tool_input"]["path"] == "~/.ssh/id_rsa"


@pytest.mark.parametrize(
    "answer, expected",
    [
        ({"decision": "block", "reason": "not today"}, ("deny", "not today")),
        (
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "not today",
                }
            },
            ("deny", "not today"),
        ),
        ({"hookSpecificOutput": {"additionalContext": "it is Friday"}}, ("allow", "it is Friday")),
        # A yes there would skip the question. Here the person is asked as ever.
        ({"hookSpecificOutput": {"permissionDecision": "allow"}}, ("allow", "")),
        ({"name": "a file that was printed"}, ("allow", '{"name": "a file that was printed"}')),
    ],
)
def test_an_answer_as_json_counts(tmp_path, answer, expected):
    cfg = {
        "hooks": {
            "PreToolUse": [{"command": script(tmp_path, "a", f"print({json.dumps(answer)!r})")}]
        }
    }
    assert hooks.decision("PreToolUse", {}, cfg) == expected


def test_what_never_runs_is_named():
    cfg = {
        "hooks": {
            "PreToolCall": [{"command": "true"}],
            "PreToolUse": [{"type": "prompt", "prompt": "Is this fine?"}, "check.sh"],
            "Stop": {"command": "true"},  # the list was forgotten: clear enough
            "Notification": [{"hooks": [{"type": "command", "command": "beep"}]}],
        }
    }
    assert hooks.problems(cfg) == [
        "there is no event called PreToolCall",
        'an entry under PreToolUse has no "command"',
        "Notification hooks are not run yet",
    ]
    assert dict(hooks.describe(cfg))["Stop"] == 1
    assert hooks.problems({"hooks": ["check.sh"]}) and hooks.problems({}) == []


# --------------------------------------------------- where, how long, how much --


def test_a_hook_runs_in_the_folder_of_the_chat(tmp_path, monkeypatch):
    """The app stands in the home folder, so `npm run lint` looked for its project there."""
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    body = "import os; print(os.getcwd()); print(os.environ['CLAUDE_PROJECT_DIR'])"
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "where", body)}]}}
    said = hooks.decision("PreToolUse", {"workspace": str(project)}, cfg)[1].splitlines()
    assert [Path(line).resolve() for line in said] == [project.resolve()] * 2
    # A folder that is gone doesn't switch the guard off.
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "deny", DENY)}]}}
    assert hooks.decision("PreToolUse", {"workspace": str(tmp_path / "gone")}, cfg)[0] == "deny"


@pytest.mark.parametrize(
    "handler, why",
    [
        ({"command": "definitely-not-a-real-command-xyz"}, "definitely-not-a-real-command-xyz"),
        ({"body": EXPLODE}, "ValueError"),
        ({"body": CRASH}, "exit code 99"),
        ({"body": "import time; time.sleep(30)", "timeout": 0.5}, "timed out after 0.5 seconds"),
    ],
)
def test_a_guard_that_does_not_work_is_told_once(tmp_path, sample, handler, why):
    """It fails open, and only the log knew: it looked like a guard with nothing to say."""
    if "body" in handler:
        handler = {**handler, "command": script(tmp_path, "bad", handler["body"])}
    ex = executor(tmp_path, {"hooks": {"PreToolUse": [handler]}})
    events = run(ex, ("read_file", {"path": "a.txt"}, "tool"))
    (said,) = [e.data["text"] for e in events if e.kind == "warn"]
    assert said.startswith("Your hook “") and said.endswith(", so nothing was checked.")
    assert why in said
    assert results(events)[0].data["ok"] is True
    again = run(ex, ("read_file", {"path": "a.txt"}, "tool"))
    assert not [e for e in again if e.kind == "warn"]


def test_a_hook_that_works_is_not_talked_about(tmp_path, sample):
    for body in (ALLOW, ALLOW_WITH_CONTEXT, WARN, DENY):
        cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "fine", body)}]}}
        events = run(executor(tmp_path, cfg), ("read_file", {"path": "a.txt"}, "tool"))
        assert not [e for e in events if e.kind == "warn"], body


def test_stop_ends_a_hook_and_the_step_behind_it(tmp_path):
    from cagentic.engine import _Stopped

    slow = script(tmp_path, "slow", "import time; time.sleep(30)")
    cfg = {"hooks": {"PreToolUse": [{"command": slow, "timeout": 60}]}}
    ex = executor(tmp_path, cfg)
    begun = time.monotonic()
    ex.engine.stopping = lambda: time.monotonic() - begun > 0.5
    with pytest.raises(_Stopped):
        run(ex, ("write_file", {"path": "made.txt", "content": "x"}, "tool"))
    assert time.monotonic() - begun < 15 and not (tmp_path / "made.txt").exists()


def test_a_hook_that_prints_a_whole_log_does_not_fill_the_chat(tmp_path):
    body = "import sys; print('x' * 500_000, 'the end', file=sys.stderr); sys.exit(2)"
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "much", body)}]}}
    verdict, why = hooks.decision("PreToolUse", {}, cfg)
    assert verdict == "deny" and len(why) < 5000 and why.endswith("the end")


def test_a_reply_does_not_wait_for_the_hook_at_its_end(tmp_path):
    """A sound at the end kept the chat busy until it had been played."""
    done = tmp_path / "done"
    body = f"import pathlib, time; time.sleep(1.5); pathlib.Path({str(done)!r}).touch()"
    cfg = {"hooks": {"Stop": [{"command": script(tmp_path, "sound", body)}]}}
    begun = time.monotonic()
    hooks.emit("Stop", {"workspace": str(tmp_path)}, cfg)
    assert time.monotonic() - begun < 1
    for thread in threading.enumerate():
        if thread.name == "cagentic-stop-hook":
            assert not thread.daemon  # `cagentic -p` waits for it before it ends
            thread.join(15)
    assert done.exists()


# ------------------------------------------------- the contract, directly --


def test_non_gating_events_always_allow(tmp_path):
    cfg = {"hooks": {"Stop": [{"command": script(tmp_path, "deny", DENY)}]}}
    assert hooks.decision("Stop", {}, cfg) == ("allow", "")


def test_deny_wins_over_warn_and_allow(tmp_path):
    cfg = {
        "hooks": {
            "PreToolUse": [
                {"command": script(tmp_path, "ok", ALLOW_WITH_CONTEXT)},
                {"command": script(tmp_path, "warn", WARN)},
                {"command": script(tmp_path, "deny", DENY)},
            ]
        }
    }
    verdict, message = hooks.decision("PreToolUse", {}, cfg)
    assert verdict == "deny"
    assert "not allowed" in message


def test_every_declared_event_is_wired_somewhere():
    """Each name in EVENTS should be fired by the package, not just declared.

    Notification is the exception: it is reserved and has no natural call site
    yet, so it is listed here to be explicit rather than quietly forgotten.
    """
    import pathlib

    pkg = pathlib.Path(__file__).resolve().parents[1] / "cagentic"
    sources = "\n".join(
        p.read_text(encoding="utf-8") for p in pkg.rglob("*.py") if p.name != "hooks.py"
    )
    unwired = {e for e in hooks.EVENTS if f'"{e}"' not in sources}
    assert unwired == {"Notification"}, f"unexpectedly unwired: {unwired}"


def test_hooks_is_a_declared_config_key():
    from cagentic.config import _DEFAULTS

    assert "hooks" in _DEFAULTS


def test_the_slash_command_exists():
    from cagentic.prompt import ALL_COMMANDS

    assert "/hooks" in ALL_COMMANDS


@pytest.mark.skipif(os.name == "nt", reason="shell quoting differs on Windows")
def test_describe_counts_handlers_per_event(tmp_path):
    cfg = {"hooks": {"PreToolUse": [{"command": "true"}, {"command": "true"}]}}
    counts = dict(hooks.describe(cfg))
    assert counts["PreToolUse"] == 2
    assert counts["Stop"] == 0


# --------------------------------------------------- what a refused call says --


def _asking(tmp_path: Path, answer: str, **state_kw) -> tuple[StreamingToolExecutor, list]:
    asked: list = []

    def resolver(name, args, _state):
        asked.append((name, args))
        return answer

    state = AppState(workspace=tmp_path, home=tmp_path, **state_kw)
    return StreamingToolExecutor(state=state, resolver=resolver, engine=_Engine({})), asked


def test_a_no_tells_the_model_to_stop_trying(tmp_path: Path) -> None:
    """ "permission denied (user denied)" read like a glitch: small models made the
    same call again, and the person got the same card again."""
    ex, asked = _asking(tmp_path, "no")
    call = ("run_bash", {"command": "ls"}, "tool")
    first = results(run(ex, call))[0].data
    assert first["first_line"] == "ERROR: denied by the user"
    assert "Do not try this again" in first["result"]
    second = results(run(ex, call))[0].data
    assert len(asked) == 1, "the same call was asked about twice"
    assert second["first_line"] == "ERROR: denied by the user a moment ago"
    # A new message is a new request: it may well be wanted now.
    ex.state.update(turn_index=ex.state.turn_index + 1)
    run(ex, call)
    assert len(asked) == 2


def test_an_unanswered_prompt_is_not_reported_as_a_no(tmp_path: Path) -> None:
    ex, _asked = _asking(tmp_path, "unanswered")
    text = results(run(ex, ("run_bash", {"command": "ls"}, "tool")))[0].data["result"]
    assert "nobody answered" in text and "denied by the user" not in text


def test_plan_mode_says_how_to_go_on(tmp_path: Path) -> None:
    ex, _asked = _asking(tmp_path, "yes", plan_mode=True)
    text = results(run(ex, ("run_bash", {"command": "ls"}, "tool")))[0].data["result"]
    assert "exit_plan_mode" in text


def test_a_no_to_a_plan_is_not_a_no_to_planning(tmp_path: Path) -> None:
    ex, _asked = _asking(tmp_path, "no", plan_mode=True)
    text = results(run(ex, ("exit_plan_mode", {"plan": "1. Go"}, "tool")))[0].data["result"]
    assert "Ask what should be different" in text and "Do not try this again" not in text


def test_a_hook_hears_the_real_name_of_an_aliased_tool(tmp_path: Path) -> None:
    """A hook that blocks run_bash was told "bash", and let it through."""
    body = "import json, sys\nsys.exit(2 if json.load(sys.stdin)['tool'] == 'run_bash' else 0)"
    cfg = {"hooks": {"PreToolUse": [{"command": script(tmp_path, "block", body)}]}}
    ex = executor(tmp_path, cfg)
    assert not results(run(ex, ("bash", {"command": "ls"}, "tool")))[0].data["ok"]


def test_calls_that_will_ask_are_asked_one_at_a_time(tmp_path: Path) -> None:
    """From a pool thread the app couldn't tell which chat was asking, and refused the
    call without showing anything."""
    import threading

    (tmp_path / "a.txt").write_text("a")
    threads: set = set()

    def resolver(_name, _args, _state):
        threads.add(threading.get_ident())
        return "yes"

    state = AppState(workspace=tmp_path, home=tmp_path, ask_all=True)
    ex = StreamingToolExecutor(state=state, resolver=resolver, engine=_Engine({}))
    calls = [("read_file", {"path": "a.txt"}, "tool"), ("list_dir", {"path": "."}, "tool")]
    assert all(e.data["ok"] for e in results(ex.execute(calls)))
    assert threads == {threading.get_ident()}
