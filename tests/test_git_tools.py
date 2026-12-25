"""Local git tools against real repositories.

These shell out to git rather than mocking it, because the thing worth testing
is the parsing of git's actual output — porcelain status codes, an empty diff,
a repo with no commits yet — and a mock would only assert that the author
remembered what git prints.

The scope boundary is itself a tested property: nothing here can reach a remote
or rewrite history, so a mistaken call cannot lose committed work.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cagentic.git_tools import t_git_commit, t_git_diff, t_git_log, t_git_status
from cagentic.state import AppState
from cagentic.tools import ToolContext

pytestmark = pytest.mark.skipif(
    subprocess.run(["git", "--version"], capture_output=True).returncode != 0,
    reason="git is not installed",
)


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "tracked.txt").write_text("original\n")
    git(tmp_path, "add", "tracked.txt")
    git(tmp_path, "commit", "-qm", "initial commit")
    return tmp_path


@pytest.fixture()
def ctx(repo: Path) -> ToolContext:
    return ToolContext(root=repo, state=AppState(workspace=repo, home=repo))


def test_status_on_a_clean_tree(ctx):
    out = t_git_status({}, ctx)
    assert "working tree clean" in out
    assert "branch: main" in out


def test_status_separates_staged_unstaged_and_untracked(ctx, repo):
    (repo / "tracked.txt").write_text("changed\n")
    (repo / "new.txt").write_text("new\n")
    (repo / "staged.txt").write_text("staged\n")
    git(repo, "add", "staged.txt")

    out = t_git_status({}, ctx)
    assert "staged.txt" in out.split("not staged")[0]
    assert "tracked.txt" in out
    assert "new.txt" in out
    assert "untracked" in out


def test_diff_shows_unstaged_changes(ctx, repo):
    (repo / "tracked.txt").write_text("rewritten\n")
    out = t_git_diff({}, ctx)
    assert "-original" in out
    assert "+rewritten" in out


def test_diff_staged_is_a_separate_view(ctx, repo):
    (repo / "tracked.txt").write_text("rewritten\n")
    git(repo, "add", "tracked.txt")

    assert t_git_diff({}, ctx) == "(no unstaged changes)"
    assert "+rewritten" in t_git_diff({"staged": True}, ctx)


def test_diff_reports_no_changes_rather_than_empty_output(ctx):
    assert t_git_diff({}, ctx) == "(no unstaged changes)"


def test_log_lists_commits(ctx):
    assert "initial commit" in t_git_log({}, ctx)


def test_commit_records_staged_work(ctx, repo):
    (repo / "tracked.txt").write_text("v2\n")
    git(repo, "add", "tracked.txt")

    out = t_git_commit({"message": "Update tracked file"}, ctx)
    assert out.startswith("OK: committed")
    assert "Update tracked file" in t_git_log({}, ctx)
    assert "working tree clean" in t_git_status({}, ctx)


def test_commit_with_all_stages_tracked_changes(ctx, repo):
    (repo / "tracked.txt").write_text("v3\n")
    out = t_git_commit({"message": "Sweep tracked changes", "all": True}, ctx)
    assert out.startswith("OK: committed")


def test_commit_with_all_does_not_sweep_up_untracked_files(ctx, repo):
    """`git add -u`, not `-A` — this is how build output gets committed."""
    (repo / "tracked.txt").write_text("v4\n")
    (repo / "junk.log").write_text("noise\n")

    t_git_commit({"message": "Only the tracked one", "all": True}, ctx)

    assert "junk.log" in t_git_status({}, ctx)  # still untracked
    listing = subprocess.run(
        ["git", "show", "--name-only", "--pretty=", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    ).stdout
    assert "junk.log" not in listing


def test_commit_can_stage_named_paths(ctx, repo):
    (repo / "a.txt").write_text("a\n")
    (repo / "b.txt").write_text("b\n")
    t_git_commit({"message": "Just a", "paths": ["a.txt"]}, ctx)

    listing = subprocess.run(
        ["git", "show", "--name-only", "--pretty=", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    ).stdout
    assert "a.txt" in listing
    assert "b.txt" not in listing


def test_commit_with_nothing_staged_says_so(ctx):
    out = t_git_commit({"message": "empty"}, ctx)
    assert out.startswith("ERROR:")
    assert "nothing staged" in out


def test_commit_requires_a_message(ctx, repo):
    (repo / "tracked.txt").write_text("v5\n")
    git(repo, "add", "tracked.txt")
    assert t_git_commit({"message": "   "}, ctx).startswith("ERROR: missing argument")


def test_outside_a_repository_every_tool_explains_itself(tmp_path):
    plain = tmp_path / "not_a_repo"
    plain.mkdir()
    ctx = ToolContext(root=plain, state=AppState(workspace=plain, home=plain))
    for tool in (t_git_status, t_git_diff, t_git_log):
        out = tool({}, ctx)
        assert out.startswith("ERROR:")
        assert "not inside a git repository" in out


def test_a_repo_with_no_commits_is_not_an_error(tmp_path):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    git(fresh, "init", "-q", "-b", "main")
    ctx = ToolContext(root=fresh, state=AppState(workspace=fresh, home=fresh))
    assert t_git_log({}, ctx) == "(no commits yet)"


def test_the_read_tools_never_prompt(repo):
    from cagentic.permissions import READ_ONLY, can_use_tool

    state = AppState(workspace=repo, home=repo)
    for name in ("git_status", "git_diff", "git_log"):
        assert name in READ_ONLY
        ok, _ = can_use_tool(name, {}, state, None)
        assert ok is True, f"{name} should not need approval"


def test_committing_is_gated(repo):
    from cagentic.permissions import READ_ONLY, can_use_tool

    assert "git_commit" not in READ_ONLY
    state = AppState(workspace=repo, home=repo)
    ok, _ = can_use_tool("git_commit", {"message": "x"}, state, lambda *a: "no")
    assert ok is False


def test_no_tool_here_can_reach_a_remote_or_rewrite_history():
    """The scope boundary is the safety property, so assert it directly."""
    import inspect

    from cagentic import git_tools

    source = inspect.getsource(git_tools)
    for forbidden in ("push", "fetch", "rebase", "reset", "--force", "checkout"):
        assert f'"{forbidden}"' not in source, f"git {forbidden} must stay in run_bash"


# -- the workspace boundary, and a workspace inside a bigger repository -------


@pytest.fixture()
def subfolder(repo: Path) -> ToolContext:
    """The workspace is sub/ of the repository; both levels have an app.py."""
    (repo / "sub").mkdir()
    for name in ("app.py", "sub/app.py"):
        (repo / name).write_text("v1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "two of them")
    (repo / "app.py").write_text("the outer change\n")
    (repo / "sub" / "app.py").write_text("the inner change\n")
    return ToolContext(root=repo / "sub", state=AppState(workspace=repo / "sub", home=repo))


def test_diff_cannot_read_a_file_outside_the_workspace(ctx, repo, tmp_path_factory):
    """Given a path outside the repository, `git diff` compares two plain files. git_diff never
    asks, so that was a way to read any file on the computer without a question."""
    secret = tmp_path_factory.mktemp("elsewhere") / "secret.txt"
    secret.write_text("TOPSECRET\n")
    for paths in (["/dev/null", str(secret)], ["tracked.txt", str(secret)], [str(secret)]):
        out = t_git_diff({"paths": paths}, ctx)
        assert out.startswith("ERROR:"), out
        assert "TOPSECRET" not in out


def test_paths_are_relative_to_the_workspace(subfolder):
    out = t_git_diff({"paths": ["app.py"]}, subfolder)
    assert "the inner change" in out
    assert "the outer change" not in out


def test_commit_takes_the_file_the_model_named(subfolder, repo):
    """It ran at the top of the repository, so "app.py" committed the other app.py."""
    out = t_git_commit({"message": "inner", "paths": ["app.py"]}, subfolder)
    assert out.startswith("OK: committed"), out
    assert "app.py" in out.splitlines()[0]
    listing = subprocess.run(
        ["git", "show", "--name-only", "--pretty=", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert listing == ["sub/app.py"]


def test_status_shows_the_workspace_and_counts_the_rest(subfolder):
    out = t_git_status({}, subfolder)
    assert "M  app.py" in out
    assert "sub/app.py" not in out
    assert "1 more change is in this repository, outside the workspace" in out


def test_commit_all_stays_inside_the_workspace(subfolder, repo):
    t_git_commit({"message": "all", "all": True}, subfolder)
    left = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True
    ).stdout
    assert left.strip() == "M app.py"


# -- names, and states that used to be reported wrongly -----------------------


def test_names_come_back_the_way_other_tools_need_them(ctx, repo):
    """`"na\\303\\257ve f\\303\\257le.txt"`, quotes included, opens nothing."""
    name = "na\u00efve f\u00efle.txt"
    (repo / name).write_text("x\n", encoding="utf-8")
    assert f"  {name}" in t_git_status({}, ctx).splitlines()
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "unusual name")
    (repo / name).write_text("y\n", encoding="utf-8")
    assert f"+++ b/{name}" in t_git_diff({}, ctx)


def test_a_rename_is_one_change(ctx, repo):
    git(repo, "mv", "tracked.txt", "new name.txt")
    out = t_git_status({}, ctx)
    assert "R  tracked.txt -> new name.txt" in out
    assert "staged (1)" in out


def test_diff_mentions_new_files_it_cannot_show(ctx, repo):
    (repo / "brand_new.py").write_text("x = 1\n")
    out = t_git_diff({}, ctx)
    assert out.startswith("(no unstaged changes)")
    assert "brand_new.py" in out


def test_a_path_that_does_not_exist_is_not_reported_as_unchanged(ctx):
    assert t_git_diff({"paths": ["nope.py"]}, ctx).startswith("ERROR:")
    assert t_git_log({"paths": ["nope.py"]}, ctx) == "(no commits touch nope.py)"


def test_a_missing_git_is_named(ctx, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert "git is not installed" in t_git_status({}, ctx)


def test_a_commit_on_a_detached_head_says_it_is_on_no_branch(ctx, repo):
    git(repo, "checkout", "-q", "--detach", "HEAD")
    assert "detached" in t_git_status({}, ctx)
    (repo / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "lost?", "all": True}, ctx)
    assert out.startswith("OK: committed")
    assert "on no branch" in out


def test_approval_shows_what_would_be_committed(ctx, repo):
    from cagentic.git_tools import commit_preview

    (repo / "tracked.txt").write_text("v2\n")
    (repo / "new.txt").write_text("n\n")
    assert commit_preview({"message": "m"}, repo) == ""
    assert "M  tracked.txt" in commit_preview({"message": "m", "all": True}, repo)
    preview = commit_preview({"message": "m", "paths": ["new.txt"]}, repo)
    assert "1 file" in preview and "A  new.txt" in preview
    # Looking must not stage anything.
    assert "untracked (1)" in t_git_status({}, ctx)
