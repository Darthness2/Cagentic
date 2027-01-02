"""Tests for the coding-agent tools absorbed from Collama, plus the
gateway's Collama-compat surface."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from cagentic import coding_tools, config
from cagentic.coding_tools import (
    t_brief,
    t_check_syntax,
    t_multi_edit,
    t_notebook_edit,
    t_pop_workspace,
    t_push_workspace,
    t_task_create,
    t_task_delete,
    t_task_update,
)
from cagentic.state import AppState
from cagentic.tasks import TaskGraph
from cagentic.teams import TeamRegistry
from cagentic.tools import (
    DEFAULT_GROUPS,
    TOOL_GROUPS,
    ToolContext,
    _all_tools,
    all_tool_schemas,
    call_problem,
    dispatch,
    mark_file_seen,
    t_config_get,
    t_task_get,
    t_task_list,
    t_tool_search,
    tidy_arguments,
)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path_factory, monkeypatch):
    """These open the state database, which is the user's own one unless told otherwise."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config")))


@pytest.fixture()
def ctx(tmp_path):
    state = AppState(workspace=tmp_path, home=tmp_path)
    return ToolContext(
        root=tmp_path, yolo=True, state=state, tasks=TaskGraph(root=tmp_path / "tasks")
    )


# ---------------------------------------------------------------- registry --


def test_every_grouped_tool_is_dispatchable():
    tools = _all_tools()
    for group, names in TOOL_GROUPS.items():
        for name in names:
            assert name in tools, f"{group}/{name} has no implementation"


def test_every_grouped_tool_has_a_schema():
    names = {s["function"]["name"] for s in all_tool_schemas(set(TOOL_GROUPS), compact=False)}
    for group, gnames in TOOL_GROUPS.items():
        for name in gnames:
            assert name in names, f"{group}/{name} has no schema"


def test_tool_search_includes_split_registries(ctx):
    assert "notebook_edit" in t_tool_search({"query": "notebook"}, ctx)
    assert "gh_list_pulls" in t_tool_search({"query": "pull requests"}, ctx)


def test_tool_search_understands_a_request_in_words(ctx):
    """It looked for the whole sentence in each description. A small model asked for "bar chart with
    rent=900", got nothing, asked for the list of all hundred tools, and gave up after minutes."""
    ctx.state.update(panels_enabled=True)

    def first(query):
        lines = t_tool_search({"query": query}, ctx).splitlines()
        return next(line.split("(")[0] for line in lines if re.match(r"\w+\(", line))

    assert first("bar chart with rent=900, food=420, fun=130") == "show_widget"
    assert first("search the web for me") == "web_search"
    assert first("remind me tomorrow") == "reminder_add"
    assert first("create a github issue") == "gh_create_issue"
    # How to call it, for a tool that the model was not shown.
    assert "web_fetch(url, " in t_tool_search({"query": "read a web page"}, ctx)
    assert "No tool" in t_tool_search({"query": "zzz"}, ctx)


def test_tool_search_says_which_tools_are_switched_off(ctx):
    """They stood in the list like the others, and the call was refused."""
    found = t_tool_search({"query": "pull requests"}, ctx)
    assert found.index("GitHub in Settings > Tools") < found.index("gh_list_pulls(")
    assert "/groups enable github" in found
    ctx.state.update(tool_groups={"system", "github"})
    assert "Settings" not in t_tool_search({"query": "pull requests"}, ctx)
    everything = t_tool_search({}, ctx)
    assert "gh_list_pulls" in everything.split("Switched off")[0]
    assert "read_file" not in everything and "Files" in everything and len(everything) < 1500
    # A chart is drawn by the app's page only.
    ctx.state.update(tool_groups=None)
    assert "show_widget" not in t_tool_search({"query": "chart"}, ctx)


def test_config_get_model_reports_the_active_runtime_model(tmp_path):
    class Engine:
        config = {"model": "configured-default"}
        model = "runtime-bare-name"
        state = AppState(
            workspace=tmp_path,
            home=tmp_path,
            active_model_spec="openai:active-session-model",
        )

    tool_ctx = ToolContext(root=tmp_path, state=Engine.state, engine=Engine())
    assert t_config_get({"key": "model"}, tool_ctx) == "model = openai:active-session-model"


def test_only_a_setting_that_counts_at_once_is_said_to_be_changed(tmp_path):
    """ "OK: theme = dark (saved)": the model said that dark mode is on. Nothing reads that key."""
    state = AppState(workspace=tmp_path, home=tmp_path)
    engine = SimpleNamespace(config={}, model="m", state=state)
    ctx = ToolContext(root=tmp_path, state=state, engine=engine)
    for key, place in (
        ("theme", "Settings > Appearance"),
        ("model", "the model menu"),
        ("yolo", "Settings > Tools"),
        ("ollama.num_ctx", "Settings > Tuning"),
        ("something", "Settings"),
    ):
        args = {"key": key, "value": "x"}
        said = dispatch("config_set", args, ctx)
        assert said.startswith("ERROR: nothing was changed") and place in said, said
        assert call_problem("config_set", args, ctx) == said, "nobody is asked for it either"
    assert engine.config == {}

    mine = {"key": "user_name", "value": " Ada "}
    assert not call_problem("config_set", mine, ctx)
    assert dispatch("config_set", mine, ctx) == "OK: the user is called Ada from now on"
    assert state.user_name == "Ada" and config.load()["user_name"] == "Ada"
    assert dispatch("config_set", {"key": "user_name", "value": "A\nB"}, ctx).startswith("ERROR")


def test_collama_coding_groups_are_default_enabled():
    assert {"coding", "workspace", "subagent"} <= DEFAULT_GROUPS
    default_names = {s["function"]["name"] for s in all_tool_schemas()}
    for name in (
        "check_syntax",
        "multi_edit",
        "notebook_edit",
        "push_workspace",
        "pop_workspace",
        "agent_call",
        "task_create",
        "task_update",
        "task_delete",
        "brief",
    ):
        assert name in default_names


# ------------------------------------------------------------ check_syntax --


def test_check_syntax_passes_valid_python(ctx, tmp_path):
    (tmp_path / "good.py").write_text("x = 1\n")
    out = t_check_syntax({"path": "good.py"}, ctx)
    assert out.startswith("syntax check: all passed")


def test_check_syntax_fails_broken_python(ctx, tmp_path):
    (tmp_path / "bad.py").write_text("def f(:\n")
    out = t_check_syntax({"path": "bad.py"}, ctx)
    assert "FAILED" in out and "SyntaxError" in out


def test_check_syntax_inline_json(ctx):
    assert t_check_syntax({"content": '{"a": 1}', "language": "json"}, ctx).startswith("PASS")
    assert t_check_syntax({"content": "{oops}", "language": "json"}, ctx).startswith("FAIL")


def test_check_syntax_gives_a_program_the_source_as_it_is(tmp_path):
    """Windows gave every line an end of its own, and a file for tsc was in its old code page."""
    show = "import sys; sys.stdout.write(ascii(sys.stdin.buffer.read())); sys.exit(3)"
    assert coding_tools._asked(sys.executable, ["-c", show], "x = 1\ny\n") == (3, "b'x = 1\\ny\\n'")
    read = "import sys; sys.stdout.write(ascii(open('ş.ts', 'rb').read())); sys.exit(3)"
    code, words = coding_tools._asked(sys.executable, ["-c", read], "ş\n", "ş.ts")
    assert (code, words) == (3, "b'\\xc5\\x9f\\n'")
    assert coding_tools._asked(None, [], "")[0] == -1


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_a_module_is_no_broken_script(ctx, tmp_path):
    """Every file with an `import` in it came back as FAIL."""
    good = {
        "module.js": 'import a from "./x.js";\nexport const b = await a();\n',
        "script.js": 'const a = require("a");\nif (a) return;\n',
    }
    bad = {"module.js": 'import a from "./x.js";\nconst b = ;\n', "script.js": "let b;\nlet b;\n"}
    for name, text in good.items():
        (tmp_path / name).write_text(text)
    assert "all passed" in t_check_syntax({"paths": list(good)}, ctx)
    for name, text in bad.items():
        (tmp_path / name).write_text(text)
        said = t_check_syntax({"path": name}, ctx)
        assert "FAIL" in said and f"{name}:2" in said and "SyntaxError" in said, said
        assert "node:internal" not in said and "outside a module" not in said


def test_typescript_is_asked_only_about_how_it_is_written(ctx, tmp_path, monkeypatch):
    """The file was looked at alone, so everything it imports was missing: FAIL, in every project."""
    tools = tmp_path / "npm of Jörg & Co"
    tools.mkdir()
    wrong = "source.ts(1,17): error TS2307: Cannot find module './b'."
    if os.name == "nt":
        script = tools / "tsc.cmd"
        script.write_text(f"@echo {wrong}\n@type source.ts\n@exit /b 2\n")
    else:
        script = tools / "tsc"
        script.write_text(f'#!/bin/sh\necho "{wrong}"\ncat source.ts\nexit 2\n')
        script.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    (tmp_path / "a.ts").write_text('import {b} from "./b";\n')
    assert "PASS  a.ts" in t_check_syntax({"path": "a.ts"}, ctx)
    (tmp_path / "a.ts").write_text("source.ts(3,5): error TS1005: ';' expected.\n")
    said = t_check_syntax({"path": "a.ts"}, ctx)
    assert "FAIL" in said and "a.ts:3: TS1005: ';' expected." in said and "TS2307" not in said
    # It is started by node, and that isn't on the path of every program. This was "ok".
    script.write_text("@node_is_not_here\n" if os.name == "nt" else "#!/bin/sh\nnode_is_not_here\n")
    said = t_check_syntax({"path": "a.ts"}, ctx)
    assert said.startswith("syntax check: nothing was checked\nSKIP  a.ts"), said
    assert "skipped (TypeScript's tsc didn't answer)" in said, said
    (tmp_path / "b.json").write_text("{}")
    said = t_check_syntax({"paths": ["a.ts", "b.json"]}, ctx)
    assert said.startswith("syntax check: 1 passed, 1 not checked\n"), said
    said = t_check_syntax({"content": "let a = 1", "language": "typescript"}, ctx)
    assert said.startswith("SKIP  <inline:typescript>"), said


def test_braces_in_quotation_marks_and_comments_close_nothing(ctx):
    css = 'a::before { content: "}"; } /* } */\n'
    assert t_check_syntax({"content": css, "language": "css"}, ctx).startswith("PASS")
    said = t_check_syntax({"content": css + "b { }\n}\n", "language": "css"}, ctx)
    assert said.startswith("FAIL") and "line 3" in said


# -------------------------------------------------------------- multi_edit --


def test_multi_edit_applies_in_order(ctx, tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("one\ntwo\nthree\n")
    mark_file_seen(ctx, p)
    out = t_multi_edit(
        {
            "path": "f.txt",
            "edits": [
                {"old_string": "one", "new_string": "1"},
                {"old_string": "two", "new_string": "2"},
            ],
        },
        ctx,
    )
    assert out.startswith("OK: applied 2 edits")
    assert p.read_text() == "1\n2\nthree\n"


def test_multi_edit_is_atomic_on_failure(ctx, tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("one\ntwo\n")
    mark_file_seen(ctx, p)
    out = t_multi_edit(
        {
            "path": "f.txt",
            "edits": [
                {"old_string": "one", "new_string": "1"},
                {"old_string": "MISSING", "new_string": "x"},
            ],
        },
        ctx,
    )
    assert out.startswith("ERROR: edit #2")
    assert p.read_text() == "one\ntwo\n"  # nothing written


# ----------------------------------------------------------- notebook_edit --


def test_notebook_edit_roundtrip(ctx, tmp_path):
    out = t_notebook_edit({"path": "nb.ipynb", "op": "insert", "source": "print(1)"}, ctx)
    assert out.startswith("OK: insert")
    nb = json.loads((tmp_path / "nb.ipynb").read_text())
    assert nb["cells"][0]["source"] == ["print(1)"]
    got = t_notebook_edit({"path": "nb.ipynb", "op": "get", "cell_index": 0}, ctx)
    assert "print(1)" in got


def test_a_changed_cell_is_the_only_change_in_the_notebook(ctx, tmp_path):
    path = tmp_path / "nb.ipynb"
    cell = {
        "cell_type": "code",
        "execution_count": 3,
        "id": "aa",
        "metadata": {},
        "outputs": [{"name": "stdout", "output_type": "stream", "text": ["é\n"]}],
        "source": ["print('é')\n", "x = 1"],
    }
    book = {"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    before = json.dumps(book, indent=2, ensure_ascii=False)
    path.write_bytes(before.encode())
    args = {"path": "nb.ipynb", "cell_index": 0}
    # It was shown, so it may be changed; that took a read_file of the raw JSON before.
    assert "print('é')" in t_notebook_edit({**args, "op": "get"}, ctx)

    out = t_notebook_edit({**args, "source": "print('é')\nx = 2"}, ctx)
    assert out.startswith("OK"), out
    assert path.read_bytes().decode() == before.replace("x = 1", "x = 2")

    # Without `source` the default, replace, emptied the cell.
    assert "missing argument 'source'" in t_notebook_edit(args, ctx)
    # A text cell with results, or a cell without an id, is a notebook Jupyter complains about.
    t_notebook_edit({**args, "source": "# Title", "cell_type": "markdown"}, ctx)
    t_notebook_edit({"path": "nb.ipynb", "op": "insert", "source": "y"}, ctx)
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    assert cells[0] == {"cell_type": "markdown", "id": "aa", "metadata": {}, "source": ["# Title"]}
    assert cells[1]["id"] and cells[1]["outputs"] == []
    assert "2 cells, 0 to 1" in t_notebook_edit({**args, "op": "delete", "cell_index": 7}, ctx)


def test_a_file_check_syntax_cannot_open_is_named(ctx, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes("x = 'é'\n".encode("cp1252"))
    assert "PASS" in t_check_syntax({"paths": ["src/a.py"]}, ctx)
    assert "Did you mean src/a.py?" in t_check_syntax({"paths": ["a.py"]}, ctx)


def test_notebook_replace_preserves_cell_type_by_default(ctx, tmp_path):
    t_notebook_edit(
        {
            "path": "nb.ipynb",
            "op": "insert",
            "cell_type": "markdown",
            "source": "before",
        },
        ctx,
    )
    result = t_notebook_edit(
        {"path": "nb.ipynb", "op": "replace", "cell_index": 0, "source": "after"},
        ctx,
    )
    assert result.startswith("OK: replace")
    notebook = json.loads((tmp_path / "nb.ipynb").read_text())
    assert notebook["cells"][0]["cell_type"] == "markdown"


# --------------------------------------------------------- workspace stack --


def test_workspace_push_pop(ctx, tmp_path):
    out = t_push_workspace({"path": "sub", "create": True}, ctx)
    assert out.startswith("OK: workspace now")
    assert ctx.root == (tmp_path / "sub").resolve()
    out = t_pop_workspace({}, ctx)
    assert out.startswith("OK: workspace restored")
    assert ctx.root == tmp_path


def test_the_old_worktree_names_still_dispatch(ctx, tmp_path):
    """These shipped as enter_worktree / exit_worktree.

    The rename was to stop the name promising a git worktree it never created,
    but a saved session or a user's muscle memory may still say the old thing.
    """
    from cagentic.tools import TOOL_ALIASES

    assert TOOL_ALIASES["enter_worktree"] == "push_workspace"
    assert TOOL_ALIASES["exit_worktree"] == "pop_workspace"


def test_a_config_pinning_the_old_group_name_still_gets_the_tools():
    from cagentic.tools import all_tool_schemas

    names = {s["function"]["name"] for s in all_tool_schemas({"worktree"})}
    assert names == {"push_workspace", "pop_workspace"}


def test_pop_workspace_on_empty_stack(ctx):
    assert t_pop_workspace({}, ctx).startswith("ERROR")


# -------------------------------------------------------------- task graph --


def test_task_graph_crud_via_tools(ctx):
    out = t_task_create({"title": "port everything"}, ctx)
    assert out.startswith("OK: created")
    tid = out.split()[2]
    assert "port everything" in t_task_get({"id": tid}, ctx)
    assert "port everything" in t_task_list({}, ctx)
    assert t_task_update({"id": tid, "status": "done"}, ctx).startswith("OK")
    assert t_task_delete({"id": tid}, ctx) == "OK: deleted: port everything"


def test_brief_set_get_delete(ctx):
    assert t_brief({"name": "s", "content": "hello"}, ctx).startswith("OK")
    assert t_brief({"op": "get", "name": "s"}, ctx) == "hello"
    assert "unknown op" in t_brief({"op": "read", "name": "s"}, ctx)
    assert t_brief({"name": "s"}, ctx) == "hello", "asking for it emptied it"
    assert t_brief({"op": "delete", "name": "s"}, ctx).startswith("OK")
    assert "(no brief" in t_brief({"op": "get", "name": "s"}, ctx)


# -------------------------------------------------------------------- teams --


def test_team_registry_roundtrip(tmp_path):
    reg = TeamRegistry(root=tmp_path / "teams")
    reg.create_team("alpha")
    tm = reg.add_teammate("alpha", "scout", role="researcher", skills=["search"])
    assert reg.get_teammate("alpha", "scout").id == tm.id
    assert reg.deliver("alpha", "scout", sender="lead", content="hi") is not None
    assert len(reg.get_teammate("alpha", tm.id).mailbox) == 1
    assert reg.delete_teammate("alpha", "scout")
    assert reg.delete_team("alpha")


def test_teams_tools_via_dispatch(ctx, tmp_path):
    ctx.teams = TeamRegistry(root=tmp_path / "teams")
    assert dispatch("team_create", {"name": "beta"}, ctx).startswith("OK")
    assert dispatch("teammate_create", {"team": "beta", "name": "dev"}, ctx).startswith("OK")
    assert "beta/dev" in dispatch("teammate_list", {}, ctx)
    assert dispatch(
        "send_message", {"team": "beta", "to": "dev", "content": "build it"}, ctx
    ).startswith("OK")
    assert "build it" in dispatch("inbox", {"team": "beta", "name": "dev"}, ctx)


@pytest.fixture()
def team(ctx, tmp_path, monkeypatch):
    """A team of one, whose helper answers from a list. `call.asked` is what it was told."""
    asked, answers = [], []

    def helper(_engine, prompt, **_kwargs):
        asked.append(prompt)
        return answers.pop(0)

    monkeypatch.setattr("cagentic.coordinator.fork_subagent", helper)
    ctx.teams = TeamRegistry(root=tmp_path / "teams")
    ctx.engine = SimpleNamespace(teams=ctx.teams, task_graph=ctx.tasks, stopping=lambda: False)

    def call(name, /, **args):
        return dispatch(name, tidy_arguments(name, args), ctx)

    call("team_create", name="docs")
    call("teammate_create", name="Ada", role="You read documents.")
    call.asked, call.answers = asked, answers
    return call


@pytest.mark.parametrize("tool", ["coordinator_run", "coordinator_tick"])
def test_the_whole_answer_of_a_teammate_comes_back(team, tool):
    # One brought its first line, the other "round 1: processed 1 teammate(s)".
    team.answers += ["Two things are wrong:\n1. the date\n2. the name"]
    assert team("send_message", to="ada", content="Check notes.txt").startswith("OK")
    said = team(tool)
    assert said.startswith("OK: Ada answered\n") and said.endswith("1. the date\n2. the name")
    assert "Check notes.txt" in team.asked[0]
    assert team(tool).startswith("(no mail for anybody")


def test_a_teammate_knows_what_was_said_to_it_before(team):
    team.answers += ["Three lines.", "Four lines."]
    team("send_message", teammate="Ada", message="Count the lines of a.txt")
    team("coordinator_run")
    team("send_message", to="Ada", content="And the other one?")
    team("coordinator_run")
    before, _, now = team.asked[1].partition("Incoming:")
    assert "Count the lines of a.txt" in before and "You: Three lines." in before
    assert "And the other one?" in now and "And the other one?" not in before


def test_mail_that_was_not_answered_is_still_there(team):
    team.answers += ["ERROR: the helper ended without an answer: Ollama isn't running."]
    team("send_message", to="ada", content="Check notes.txt")
    failed = team("coordinator_run")  # and it isn't tried five times in a row
    assert failed.startswith("ERROR: the helper ended without an answer: Ollama isn't running.")
    assert "Check notes.txt" in team("inbox", name="ada")
    team.answers += ["It is fine."]
    assert "It is fine." in team("coordinator_run")


def test_a_teammate_that_was_at_work_when_the_app_was_closed_works_again(team, ctx):
    team("send_message", to="ada", content="Check notes.txt")
    left = ctx.teams.get_teammate("docs", "ada")
    left.busy = True
    ctx.teams.update_teammate(left)
    team.answers += ["It is fine."]
    assert "It is fine." in team("coordinator_run")


def test_a_team_takes_the_open_tasks_only_when_asked_to(team, ctx):
    # `coordinator_run` took any that was there, and "Renew my passport" was ticked off.
    ctx.tasks.create("Renew my passport")
    assert team("coordinator_run").startswith("(no mail for anybody")
    team("teammate_create", name="ada", skills="docs, tests")  # nobody of that name twice
    assert team("teammate_list").count("Ada") == 1
    assert team("coordinator_run", auto_claim=True).startswith("(no mail for anybody")
    task = ctx.tasks.create("Write the docs")
    team.answers += ["Written."]
    assert "Written." in team("coordinator_run", auto_claim=True)
    assert [t.title for t in ctx.tasks.list(status="done")] == [task.title]


def test_somebody_who_is_not_on_the_team(team):
    assert team("send_message", to="Bob", content="Hi").endswith("There is: Ada")
    assert team("teammate_delete", id="ada").startswith("OK: Ada is not on the team docs")
    team("team_create", name="shop")
    unclear = team("send_message", to="Ada", content="Hi")
    assert "missing argument 'team'. There is: docs, shop" in unclear
    assert team("team_delete", team="docs") == "OK: deleted"


# ------------------------------------------------------------------- effort --


def test_effort_section_in_system_prompt(tmp_path):
    from cagentic.engine import fetch_system_prompt_parts

    state = AppState(workspace=tmp_path, home=tmp_path)
    state.effort = "high"
    assert "EFFORT LEVEL: HIGH" in fetch_system_prompt_parts(state)
    state.effort = "low"
    assert "EFFORT LEVEL: LOW" in fetch_system_prompt_parts(state)
    # Last, where small models heed it, and where a change costs a local model little reading.
    (tmp_path / "AGENTS.md").write_text("Use tabs.", encoding="utf-8")
    prompt = fetch_system_prompt_parts(state)
    assert prompt.index("EFFORT LEVEL: LOW") > prompt.index("Use tabs.")


# ---------------------------------------------------- gateway compat surface --


def _make_gateway(tmp_path, port):
    from cagentic.agent import Agent
    from cagentic.gateway import Gateway
    from cagentic.ollama_client import OllamaClient

    agent = Agent(OllamaClient("http://localhost:11434"), "testmodel", tmp_path)
    return Gateway(agent, {"gateway": {"port": port}}, port=port)


def test_gateway_collama_compat_endpoints(tmp_path, monkeypatch):
    import urllib.request

    from cagentic import config as _config

    # /api/effort persists to config — don't let the test touch the real file.
    monkeypatch.setattr(_config, "save", lambda cfg: None)
    gw = _make_gateway(tmp_path, 18991)
    assert gw.start(), gw.error
    try:

        def req(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            r = urllib.request.Request(
                f"http://127.0.0.1:18991{path}",
                data=data,
                headers={"X-Cagentic-Token": gw.token, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(r) as resp:
                return json.loads(resp.read())

        b = req("/api/bootstrap")
        for key in ("workspace", "effort", "yolo", "models", "model"):
            assert key in b
        assert req("/api/effort", {"effort": "high"}) == {"ok": True, "effort": "high"}
        assert gw.agent.state.effort == "high"
        sub = tmp_path / "proj"
        sub.mkdir()
        assert req("/api/workspace", {"path": str(sub)})["ok"] is True
        assert "sessions" in req("/api/sessions")
        assert req("/api/session/new", {"title": "t"})["ok"] is True
    finally:
        gw.stop()
