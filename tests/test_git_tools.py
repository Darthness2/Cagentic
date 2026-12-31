"""Local git tools against real repositories.

These shell out to git rather than mocking it, because the thing worth testing
is the parsing of git's actual output — porcelain status codes, an empty diff,
a repo with no commits yet — and a mock would only assert that the author
remembered what git prints.

The scope boundary is itself a tested property: nothing here can reach a remote
or rewrite history, so a mistaken call cannot lose committed work.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import processes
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


def test_a_list_of_files_in_one_piece_is_a_list(ctx, repo):
    for name in ("one.txt", "two.txt", "a, b.txt"):
        (repo / name).write_text("x\n")
    said = t_git_commit({"message": "Both", "paths": ["one.txt, two.txt"]}, ctx)
    assert "(2 files: one.txt, two.txt)" in said, said
    said = t_git_commit({"message": "One", "paths": ["a, b.txt"]}, ctx)
    assert "(1 file: a, b.txt)" in said, said
    assert t_git_commit({"message": "No", "paths": ["x" * 5000]}, ctx).startswith("ERROR: ")
    said = t_git_commit({"message": "No", "paths": ["one.txt, nothing.txt"]}, ctx)
    assert said.startswith("ERROR: ") and "one.txt, nothing.txt" in said, said


def test_commit_with_nothing_staged_says_so(ctx):
    out = t_git_commit({"message": "empty"}, ctx)
    assert out == "ERROR: nothing to commit, no file has changed."
    (ctx.root / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "empty"}, ctx)
    assert out.startswith("ERROR: nothing staged to commit")
    # "Pass all=true" was the answer to all=true as well.
    git(ctx.root, "checkout", "-q", "tracked.txt")
    (ctx.root / "new.txt").write_text("n\n")
    out = t_git_commit({"message": "empty", "all": True}, ctx)
    assert out.startswith("ERROR: nothing to commit but new files") and out.endswith(": new.txt")
    out = t_git_commit({"message": "same", "paths": ["tracked.txt"]}, ctx)
    assert out == "ERROR: nothing to commit, no change since the last commit in: tracked.txt"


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


def test_what_a_commit_changed_can_be_read(ctx, repo, tmp_path_factory):
    """ "What did I do in the last commit?" was answered with "(no unstaged changes)"."""
    (repo / "tracked.txt").write_text("better\n")
    git(repo, "commit", "-qam", "Make it better", "-m", "It was only the original.")
    out = t_git_diff({"commit": "HEAD"}, ctx)
    assert "Make it better" in out and "It was only the original." in out
    assert "-original" in out and "+better" in out
    first = t_git_diff({"commit": "HEAD~1"}, ctx)
    assert "initial commit" in first and "+original" in first and "better" not in first
    assert "tracked.txt | 2 +-" in t_git_diff({"commit": "HEAD", "stat": True}, ctx)
    # Only what it did in the workspace, and what it did to a file.
    (repo / "sub").mkdir()
    (repo / "sub" / "in.txt").write_text("in\n")
    (repo / "tracked.txt").write_text("best\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Two files")
    inside = ToolContext(root=repo / "sub", state=ctx.state)
    out = t_git_diff({"commit": "HEAD"}, inside)
    assert "+in" in out and "best" not in out
    assert "changed nothing in this folder" in t_git_diff({"commit": "HEAD~1"}, inside)
    out = t_git_diff({"commit": "HEAD", "paths": ["sub/in.txt"]}, ctx)
    assert "+in" in out and "best" not in out
    # Something else than a commit, or an option of git's.
    aside = tmp_path_factory.mktemp("aside") / "written"
    for wrong in ("nothing", f"--output={aside}", "HEAD~99", "HEAD:tracked.txt"):
        out = t_git_diff({"commit": wrong}, ctx)
        assert out.startswith("ERROR: ") and "git_log" in out, out
    assert not aside.exists()


def test_what_a_merge_brought_in_can_be_read(ctx, two_sides):
    git(two_sides, "merge", "-q", "-X", "theirs", "--no-edit", "other")
    out = t_git_diff({"commit": "HEAD"}, ctx)
    assert "Merge branch 'other'" in out and "-ours" in out and "+theirs" in out, out


@pytest.mark.skipif(os.name == "nt", reason="the program is a shell script")
def test_reading_starts_no_program_that_the_folder_names(ctx, repo, tmp_path_factory):
    """These tools never ask, and a folder that came as a zip brings its own settings for git."""
    aside = tmp_path_factory.mktemp("aside")
    program = aside / "program"
    program.write_text(f"#!/bin/sh\ntouch {aside}/started\ncat\n")
    program.chmod(0o755)
    (repo / ".gitattributes").write_text("*.txt diff=x\n")
    (repo / "tracked.txt").write_text("better\n")
    for key in ("diff.x.textconv", "diff.external", "core.fsmonitor", "gpg.program"):
        git(repo, "config", key, str(program))
    git(repo, "config", "log.showSignature", "true")
    for tool, args in (
        (t_git_status, {}),
        (t_git_diff, {}),
        (t_git_diff, {"commit": "HEAD"}),
        (t_git_log, {}),
    ):
        assert "tracked.txt" in tool(args, ctx) or tool is t_git_log
        assert not (aside / "started").exists(), (tool, args)


def test_a_missing_git_is_named(ctx, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.setattr(processes, "_places_of_a_new_terminal", lambda: [])  # a Mac's /usr/bin
    assert "git is not installed" in t_git_status({}, ctx)


def test_a_commit_on_a_detached_head_says_it_is_on_no_branch(ctx, repo):
    git(repo, "checkout", "-q", "--detach", "HEAD")
    assert "detached" in t_git_status({}, ctx)
    (repo / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "lost?", "all": True}, ctx)
    assert out.startswith("OK: committed")
    assert "on no branch" in out


def test_approval_shows_what_would_be_committed(ctx, repo):
    """The card said "message: m, all: true", and nothing about the files."""
    from cagentic.permissions import describe_request

    def asked(**args) -> str:
        return describe_request("git_commit", {"message": "Say more", **args}, ctx.state)

    (repo / "tracked.txt").write_text("v2\n")
    (repo / "new.txt").write_text("n\n")
    assert asked(all=True) == "Say more\n\n1 file:\n  tracked.txt"
    assert asked(paths=["new.txt"]) == "Say more\n\n1 file:\n  new.txt (new)"
    # Looking must not stage anything.
    assert "untracked (1)" in t_git_status({}, ctx)
    # What was staged before goes along, wherever it is.
    git(repo, "add", "new.txt")
    (repo / "tracked.txt").unlink()
    assert asked(paths=["tracked.txt"]).endswith(
        "2 files:\n  new.txt (new)\n  tracked.txt (deleted)"
    )
    (repo / "sub").mkdir()
    (repo / "sub" / "deep.txt").write_text("d\n")
    inside = AppState(workspace=repo / "sub", home=repo)
    shown = describe_request("git_commit", {"message": "m", "paths": ["deep.txt"]}, inside)
    assert shown == "m\n\n2 files:\n  ../new.txt (new)\n  deep.txt (new)"


def test_nobody_is_asked_about_a_commit_that_cannot_be_made(ctx, repo, tmp_path_factory):
    from cagentic.tools import call_problem

    assert "no file has changed" in call_problem("git_commit", {"message": "m"}, ctx)
    (repo / "tracked.txt").write_text("v2\n")
    assert call_problem("git_commit", {"message": "m", "all": True}, ctx) == ""
    assert "missing argument 'message'" in call_problem("git_commit", {"all": True}, ctx)
    elsewhere = tmp_path_factory.mktemp("plain")
    plain = ToolContext(root=elsewhere, state=AppState(workspace=elsewhere, home=elsewhere))
    assert "not inside a git repository" in call_problem("git_commit", {"message": "m"}, plain)


# -- a merge, a rebase ---------------------------------------------------------


@pytest.fixture()
def two_sides(repo) -> Path:
    """`main` and `other` have both changed tracked.txt."""
    for branch, text in (("other", "theirs\n"), ("main", "ours\n")):
        git(repo, "checkout", "-q", *([] if branch == "main" else ["-b"]), branch)
        (repo / "tracked.txt").write_text(text)
        git(repo, "commit", "-qam", branch)
    return repo


def conflict(repo: Path, *args: str) -> None:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    assert "CONFLICT" in done.stdout, done


@pytest.mark.parametrize("how", [{"all": True}, {"paths": ["tracked.txt"]}, {}])
def test_the_marks_of_a_conflict_are_never_committed(ctx, two_sides, how):
    """`git add` takes the file for solved: the merge was over, with both versions in the file."""
    conflict(two_sides, "merge", "other")
    status = t_git_status({}, ctx)
    assert "halfway through a git merge" in status and "in conflict (1)" in status

    out = t_git_commit({"message": "Merge", **how}, ctx)
    assert out.startswith("ERROR: the marks of a conflict") and "tracked.txt" in out
    assert (two_sides / ".git" / "MERGE_HEAD").exists()

    # Solved. A heading that is underlined is not a mark.
    (two_sides / "tracked.txt").write_text("Contact\n=======\nboth\n")
    out = t_git_commit({"message": "Merge", **how}, ctx)
    if how:
        assert out.startswith("OK: committed")
        assert not (two_sides / ".git" / "MERGE_HEAD").exists()
    else:
        assert out.startswith("ERROR: still in conflict: tracked.txt")


def test_a_merge_that_keeps_our_side_can_be_committed(ctx, two_sides):
    """Nothing is different from the last commit then, and the merge is still to be recorded."""
    conflict(two_sides, "merge", "other")
    (two_sides / "tracked.txt").write_text("ours\n")
    out = t_git_commit({"message": "Keep ours", "all": True}, ctx)
    assert out.startswith("OK: committed") and "halfway" not in t_git_status({}, ctx)


def test_a_commit_in_the_middle_of_a_rebase_is_not_called_lost(ctx, two_sides):
    conflict(two_sides, "rebase", "other")
    assert "`git rebase --continue` goes on" in t_git_status({}, ctx)
    (two_sides / "tracked.txt").write_text("both\n")
    out = t_git_commit({"message": "Both", "all": True}, ctx)
    assert out.startswith("OK: committed")
    assert "`git rebase --continue` goes on" in out and "on no branch" not in out


# -- what stops a commit ---------------------------------------------------------


def hook(repo: Path, name: str, *lines: str) -> None:
    path = repo / ".git" / "hooks" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes("\n".join(["#!/bin/sh", *lines, ""]).encode())
    path.chmod(0o755)


def test_a_hook_that_says_no_is_told_from_git(ctx, repo):
    hook(repo, "pre-commit", "echo 'tracked.txt: 3 mistakes' >&2", "exit 1")
    (repo / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "m", "all": True}, ctx)
    assert out.startswith("ERROR: a check before the commit (a git hook) said no")
    assert "tracked.txt: 3 mistakes" in out


def test_a_hook_that_asks_gets_no_answer(ctx, repo):
    hook(repo, "pre-commit", "read answer || { echo 'nobody there'; exit 1; }")
    (repo / "tracked.txt").write_text("v2\n")
    assert "nobody there" in t_git_commit({"message": "m", "all": True}, ctx)


def ended(ctx, args: dict, repo: Path) -> tuple[str, float]:
    """A commit, with Stop pressed once its hook has begun, and how long it took from there. It was
    pressed after a second, and a busy Windows had not got as far as the hook by then."""
    pressed: list[float] = []

    def stopping() -> bool:
        if not pressed and (repo / "begun").exists():
            pressed.append(time.monotonic())
        return bool(pressed)

    ctx.engine = SimpleNamespace(stopping=stopping)
    out = t_git_commit(args, ctx)
    assert pressed, out
    return out, time.monotonic() - pressed[0]


def test_stop_ends_a_commit_and_the_check_it_waits_for(ctx, repo):
    """It sat through the whole test run of a pre-commit hook, and then made the commit."""
    hook(repo, "pre-commit", "echo testing", "touch begun", "sleep 30", "touch ran-to-the-end")
    (repo / "tracked.txt").write_text("v2\n")
    out, took = ended(ctx, {"message": "m", "all": True}, repo)
    assert took < 15
    assert out == "ERROR: stopped by the user, so nothing was committed.\ntesting"
    assert "m" not in t_git_log({}, ctx).split()

    # Nothing it left behind is in the way of the next one.
    hook(repo, "pre-commit", "exit 0")
    ctx.engine = None
    assert t_git_commit({"message": "m", "all": True}, ctx).startswith("OK: committed")


def test_a_commit_that_was_made_counts_whatever_ends_after_it(ctx, repo):
    hook(repo, "post-commit", "touch begun", "sleep 30")
    (repo / "tracked.txt").write_text("v2\n")
    out, took = ended(ctx, {"message": "made", "all": True}, repo)
    assert out.startswith("OK: committed") and took < 15
    assert "made" in t_git_log({}, ctx)


def test_a_commit_that_takes_too_long_says_that_nothing_was_committed(ctx, repo, monkeypatch):
    monkeypatch.setattr("cagentic.git_tools.COMMIT_TIMEOUT", 1)
    hook(repo, "pre-commit", "sleep 30")
    (repo / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "m", "all": True}, ctx)
    assert out == "ERROR: timed out after 1 second, so nothing was committed."


def test_a_commit_without_a_name_says_what_is_missing(ctx, repo, monkeypatch):
    for name in (
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(repo / "none"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(repo, "config", "--unset", "user.name")
    git(repo, "config", "--unset", "user.email")
    git(repo, "config", "user.useConfigOnly", "true")  # or git makes one up from the computer's
    (repo / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "m", "all": True}, ctx)
    assert out.startswith("ERROR: git doesn't know whose name goes on a commit")
    assert "Ask the user" in out


def test_a_lock_that_was_left_behind_is_named(ctx, repo):
    lock = repo / ".git" / "index.lock"
    lock.write_text("")
    (repo / "tracked.txt").write_text("v2\n")
    out = t_git_commit({"message": "m", "all": True}, ctx)
    assert "left its lock behind" in out and str(lock) in out
    assert lock.exists()  # it can be that of a git that is running


def test_no_program_is_taken_from_the_folder_we_stand_in(tmp_path, monkeypatch):
    """Windows looks there first, and a cloned repository can bring a git.exe along."""
    from cagentic import processes

    planted = tmp_path / ("git.exe" if os.name == "nt" else "git")
    planted.write_text("#!/bin/sh\necho planted\n")
    planted.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", os.environ["PATH"]]))
    found = processes.program("git")
    assert found and Path(found) != planted and os.path.isabs(found)
