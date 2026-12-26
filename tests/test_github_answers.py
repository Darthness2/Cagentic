"""What the GitHub tools do with a repository as a person names it, and with what GitHub refuses.

A web address, a folder that is a clone, or just the name of a repository ended in "HTTP 404" and
JSON. "Not Found" stood for a private repository, a typing mistake and a token without rights alike,
a file over one megabyte was an empty one, and a page full of pull requests was "(no issues)".
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from github_stand_in import GitHub, issue

from cagentic import engine, github, hang_up, permissions, steps, tool_labels, tools
from cagentic.state import AppState


@pytest.fixture(autouse=True)
def without_a_token_of_this_computer(monkeypatch):
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def hub(monkeypatch):
    with GitHub() as server:
        monkeypatch.setattr(github, "API", server.address)
        yield server


@pytest.fixture
def clone(tmp_path):
    folder = tmp_path / "tool"
    folder.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    remote = ["git", "remote", "add", "origin", "https://github.com/octo/tool.git"]
    subprocess.run(remote, cwd=folder, check=True)
    return folder


def _call(name: str, root: Path, token: str | None = "good", **args) -> str:
    ctx = tools.ToolContext(root, github_token=token)
    return tools.dispatch(name, args, ctx)


@pytest.mark.parametrize(
    "typed",
    [
        "octo/tool",
        "https://github.com/octo/tool",
        "https://github.com/octo/tool/issues/12?x=1#c",
        "http://www.github.com/octo/tool/",
        "github.com/octo/tool.git",
        "git@github.com:octo/tool.git",
        "ssh://git@ssh.github.com:443/octo/tool.git",
        "git@github-work:octo/tool.git",  # an account's own name for it in ~/.ssh/config
        "https://api.github.com/repos/octo/tool/issues",
        "<https://github.com/octo/tool>",
        "octo/tool/",
    ],
)
def test_a_repository_is_known_the_way_people_have_it(typed):
    assert github.named(typed) == "octo/tool"


@pytest.mark.parametrize(
    "typed",
    [
        "",
        "tool",
        "../tool",
        "octo/..",
        "https://github.com/octo",
        "https://github.com.evil.example/a/b",
    ],
)
def test_what_names_no_repository_is_none(typed):
    assert github.named(typed) == ""


def test_a_name_that_begins_with_github_is_a_name():
    assert github.named("github/gitignore") == "github/gitignore"


def test_the_repository_is_the_one_the_folder_is_a_clone_of(hub, clone, tmp_path):
    assert "full_name: octo/tool" in _call("gh_get_repo", clone)
    # "My repo tool": the folder's own, and elsewhere one of the token's owner.
    assert "full_name: octo/tool" in _call("gh_get_repo", clone, repo="Tool")
    said = _call("gh_get_repo", tmp_path, repo="tool")
    assert said.startswith("ERROR: there is no repository ada/tool, or the access token may not")
    assert "which repository?" in _call("gh_get_repo", tmp_path)
    other = _call("gh_get_repo", tmp_path, repo="https://gitlab.com/octo/tool")
    assert "is not a repository on github.com" in other


def test_a_folder_next_door_is_no_repository_on_github(clone):
    subprocess.run(["git", "remote", "set-url", "origin", "../backup"], cwd=clone, check=True)
    assert github.of_clone(clone) == ""


@pytest.mark.parametrize(
    ("token", "answer", "words"),
    [
        ("good", None, "there is no repository octo/secret, or the access token may not see it."),
        (None, None, "there is no public repository octo/secret. A private one can only be seen"),
        ("old", None, "GitHub didn't accept the access token. It may have expired"),
        (
            "good",
            (
                404,
                {"message": "Not Found"},
                {"X_OAuth_Scopes": "gist", "X_Accepted_OAuth_Scopes": "repo"},
            ),
            "It lacks the scope 'repo': https://github.com/settings/tokens",
        ),
        (
            "good",
            (
                403,
                {"message": "Resource protected by organization SAML enforcement."},
                {"X_GitHub_SSO": "required; url=https://github.com/orgs/octo/sso?a=1"},
            ),
            "The user does that at https://github.com/orgs/octo/sso?a=1",
        ),
        (
            "good",
            (
                403,
                {"message": "Resource not accessible by personal access token"},
                {"X_Accepted_GitHub_Permissions": "pull_requests=read; contents=read"},
            ),
            "It needs the permission 'pull requests: read or contents: read'.",
        ),
        (
            "good",
            (403, {"message": "You have exceeded a secondary rate limit."}, {"Retry_After": "60"}),
            "for now: try again in 1 minute",
        ),
        (
            "good",
            (451, {"message": "Repository access blocked"}),
            "GitHub said no: Repository access blocked",
        ),
        (
            "good",
            (502, b"<html>Bad gateway</html>"),
            "GitHub has a problem of its own right now (502)",
        ),
    ],
)
def test_a_refusal_says_what_it_means_and_what_to_do(hub, tmp_path, token, answer, words):
    if answer:
        hub.said[("GET", "/repos/octo/secret")] = answer
    said = _call("gh_get_repo", tmp_path, token, repo="octo/secret")
    assert said.startswith("ERROR: ") and words in said, said
    assert "{" not in said and "HTTP" not in said
    row = steps.told("gh_get_repo", {"repo": "octo/secret"}, said)
    assert row["step"] == "Couldn\u2019t look at a repository"


def test_the_end_of_the_rate_limit_is_said(hub, tmp_path):
    until = time.time() + 1500
    late = {"X_RateLimit_Remaining": "0", "X_RateLimit_Reset": str(int(until))}
    body = {"message": "API rate limit exceeded for 203.0.113.7. (But here's the good news: …)"}
    hub.said[("GET", "/repos/octo/tool")] = (403, body, late)
    said = _call("gh_get_repo", tmp_path, None, repo="octo/tool")
    clock = time.strftime("%H:%M", time.localtime(int(until)))
    assert clock in said and "With an access token it takes far more" in said
    assert "203.0.113.7" not in said
    assert "access token" not in _call("gh_get_repo", tmp_path, repo="octo/tool")


def test_a_big_file_is_not_an_empty_one(hub, tmp_path):
    hub.files = {"big.txt": b"a line of a long file\n" * 60_000, "empty.txt": b""}
    said = _call("gh_get_file", tmp_path, repo="octo/tool", path="big.txt")
    assert said.startswith("big.txt in octo/tool  (lines 1-") and " of 60,000)\n" in said
    assert "Read on with start_line=" in said
    page = _call("gh_get_file", tmp_path, repo="octo/tool", path="big.txt", start_line=59_999)
    assert page.splitlines()[1:] == ["59999  a line of a long file", "60000  a line of a long file"]
    empty = _call("gh_get_file", tmp_path, repo="octo/tool", path="empty.txt")
    assert empty == "empty.txt in octo/tool  (empty file)"


def test_files_are_read_by_what_they_are(hub, tmp_path):
    hub.files = {
        "src/Grüße aus Köln.txt": "Schöne Grüße\n".encode("latin-1"),
        "logo.png": b"\x89PNG\r\n\x1a\n" + bytes(range(256)),
    }
    said = _call("gh_get_file", tmp_path, repo="octo/tool", path="/src/Grüße aus Köln.txt")
    assert said.endswith("(1 line)\n    1  Schöne Grüße")
    address = "https://github.com/octo/tool/blob/main/src/Gr%C3%BC%C3%9Fe%20aus%20K%C3%B6ln.txt"
    assert _call("gh_get_file", tmp_path, path=address).endswith("Schöne Grüße")
    assert hub.asked[-1]["query"] == {"ref": "main"}
    picture = _call("gh_get_file", tmp_path, repo="octo/tool", path="logo.png")
    assert picture.startswith(
        "ERROR: not a text file (264 bytes): logo.png. The user can open it at"
    )
    folder = _call("gh_get_file", tmp_path, repo="octo/tool", path="")
    assert folder == "/ in octo/tool  (2 entries)\nsrc/\nlogo.png  (264 bytes)"
    missing = _call("gh_get_file", tmp_path, repo="octo/tool", path="nope.md", ref="v1")
    assert missing == "ERROR: there is no 'nope.md' at 'v1' in octo/tool"


def test_issues_are_found_behind_a_page_of_pull_requests(hub, tmp_path):
    hub.issues = [issue(n, f"Change {n}", pull=True) for n in range(400, 250, -1)]
    hub.issues += [issue(12, "It crashes", by=None, labels=[{"name": "bug"}], comments=3)]
    said = _call("gh_list_issues", tmp_path, repo="octo/tool")
    assert said == "#12    [open  ] It crashes  (ghost; bug; 3 comments)"
    assert steps.told("gh_list_issues", {}, said)["outcome"] == "1 issue"
    hub.issues += [issue(n, "More") for n in range(11, 0, -1)]
    said = _call("gh_list_issues", tmp_path, repo="octo/tool", limit=5)
    assert len(said.splitlines()) == 6 and "limit=100 shows more" in said


def test_an_issue_is_read_with_what_was_said_under_it(hub, tmp_path):
    hub.issues = [issue(12, "It crashes", by=None, body="When I **save**.\r\n", comments=2)]
    hub.comments[12] = [
        {"user": None, "body": "Same here", "created_at": "2026-12-02T10:00:00Z"},
        {"user": {"login": "bob"}, "body": "Fixed in 2.0", "created_at": "2026-12-03T10:00:00Z"},
    ]
    said = _call("gh_get_issue", tmp_path, repo="octo/tool", number="#12")
    assert said.startswith(
        "It crashes  (open, 2 comments)\nissue #12 in octo/tool, by ghost on 2026-"
    )
    assert "When I **save**.\n" in said
    assert "--- ghost on 2026-12-02 ---\nSame here" in said
    assert said.endswith("--- bob on 2026-12-03 ---\nFixed in 2.0")
    by_address = _call("gh_get_issue", tmp_path, number="https://github.com/octo/tool/issues/12")
    assert by_address == said
    assert "gh_get_issue" in permissions.READ_ONLY and "gh_get_issue" in tools.TOOL_GROUPS["github"]
    gone = _call("gh_get_issue", tmp_path, repo="octo/tool", number=99)
    assert gone == "ERROR: there is no issue or pull request 99 in octo/tool"


def test_a_pull_request_says_what_it_changes(hub, tmp_path):
    pull = issue(5, "Faster", pull=True, draft=True, additions=3, deletions=1, changed_files=2)
    pull |= {"head": {"label": "ada:fast", "ref": "fast"}, "base": {"ref": "main"}}
    hub.said[("GET", "/repos/octo/tool/pulls/5")] = (200, pull)
    files = [
        {
            "filename": "a.py",
            "status": "modified",
            "additions": 3,
            "deletions": 1,
            "patch": "@@\n-x\n+y",
        },
        {"filename": "b.png", "status": "added", "additions": 0, "deletions": 0},
        {
            "filename": "c.py",
            "status": "added",
            "additions": 1,
            "deletions": 0,
            "patch": "+z" * 9000,
        },
    ]
    hub.said[("GET", "/repos/octo/tool/pulls/5/files")] = (200, files)
    said = _call("gh_get_pull", tmp_path, repo="octo/tool", number=5)
    assert said.startswith("Faster  (a draft, 2 files)\npull request #5 in octo/tool, by ada on ")
    assert "from ada:fast into main, +3 -1" in said and "modified: a.py +3 -1" in said
    assert "--- a.py ---\n@@\n-x\n+y" in said and "--- b.png ---\n(not text, or too long)" in said
    assert said.endswith("[The changes of 1 more file don't fit here.]")


def test_the_api_answers_without_its_addresses(hub, tmp_path):
    labels = [{"id": 1, "url": "https://api.github.com/x", "name": "bug", "color": "f00"}]
    hub.issues = [issue(12, "It crashes", body="When I save.", labels=labels)]
    said = _call("github_api", tmp_path, path="repos/octo/tool/issues/12")
    assert '"user": "ada"' in said and "When I save." in said and '"name": "bug"' in said
    assert "api.github.com" not in said and "node_id" not in said and "null" not in said
    assert '"html_url": "https://github.com/octo/tool/issues/12"' in said
    page = _call("github_api", tmp_path, path="https://github.com/octo/tool/issues/12")
    assert page == said


def test_a_search_stays_in_the_repository_that_was_named(tmp_path):
    """It was left aside, and "where does octo/tool save files" was answered from all of GitHub, or
    from the project's own repository."""
    asked = []

    def answer(path, ctx, params):
        asked.append(params["q"])
        return {"items": [{"repository": {"full_name": "octo/tool"}, "path": "save.py"}]}

    with patch.object(github, "_json", answer):
        for mine in (None, "ada/site"):
            ctx = tools.ToolContext(tmp_path, github_token="good", default_repository=mine)
            for args in (
                {"query": "save", "repository": "https://github.com/octo/tool"},
                {"query": "save"},
                {"query": "save repo:a/b"},
            ):
                fixed = tools.tidy_arguments("gh_search_code", args)
                assert tools.dispatch("gh_search_code", fixed, ctx) == "octo/tool  save.py"
    assert asked[:3] == ["save repo:octo/tool", "save", "save repo:a/b"]
    assert asked[3:] == ["save repo:octo/tool", "save repo:ada/site", "save repo:a/b"]


def test_what_github_finds_wrong_is_passed_on_in_words(hub, tmp_path):
    errors = [
        {"resource": "PullRequest", "code": "custom", "message": "No commits between main and x"},
        {"resource": "PullRequest", "field": "head", "code": "invalid"},
    ]
    body = {"message": "Validation Failed", "errors": errors, "documentation_url": "https://x"}
    hub.said[("POST", "/repos/octo/tool/pulls")] = (422, body)
    new = {"method": "POST", "path": "/repos/octo/tool/pulls", "body": {"title": "T"}}
    said = _call("github_api", tmp_path, **new)
    assert said == "ERROR: GitHub said no: No commits between main and x. head isn't valid"
    hub.said[("PUT", "/repos/octo/tool/pulls/5/merge")] = (405, {"message": "Not mergeable"})
    merge = {"method": "PUT", "path": "/repos/octo/tool/pulls/5/merge"}
    assert _call("github_api", tmp_path, **merge) == "ERROR: GitHub said no: Not mergeable"


def test_stop_ends_the_wait_for_github(hub, tmp_path):
    hub.silent = True
    call, began = hang_up.Call(), time.monotonic()
    threading.Timer(0.3, call.hang_up).start()
    with hang_up.on(call):
        said = _call("gh_get_repo", tmp_path, repo="octo/tool")
    assert time.monotonic() - began < 5 and "the reply was stopped" in said


@pytest.mark.parametrize(
    ("method", "path", "body", "words"),
    [
        (
            "PUT",
            "/repos/octo/tool/pulls/5/merge",
            {"merge_method": "squash"},
            "Merge pull request #5 in octo/tool\nmerge method: squash",
        ),
        (
            "POST",
            "https://github.com/octo/tool/issues/12/comments",
            {"body": "Fixed"},
            "Comment on #12 in octo/tool\nbody: Fixed",
        ),
        (
            "patch",
            "repos/octo/tool/issues/12",
            {"state": "closed"},
            "Close #12 in octo/tool\nstate: closed",
        ),
        ("DELETE", "/repos/octo/tool", None, "Delete the whole repository octo/tool"),
        (
            "DELETE",
            "/repos/octo/tool/git/refs/heads/feature/a%20b",
            None,
            "Delete the branch feature/a b in octo/tool",
        ),
        (
            "PUT",
            "/repos/octo/tool/contents/docs/a.md",
            {"message": "m", "content": "R3LDvMOfZQo="},
            "Save the file docs/a.md in octo/tool\nmessage: m\ncontent: Grüße",
        ),
        ("POST", "/gists", {"public": True}, "POST /gists\npublic: true"),
        ("GET", "/repos/octo/tool/labels", None, "Only read octo/tool/labels"),
    ],
)
def test_the_card_says_what_a_yes_does(method, path, body, words):
    asked = {"method": method, "path": path, "body": body}
    assert permissions.describe_request("github_api", asked) == words


@pytest.mark.parametrize(
    ("sent", "words", "wire"),
    [
        # The text of a comment is a "body" as well, inside the body.
        (
            {"path": "/repos/octo/tool/issues/12/comments", "method": "POST", "body": "Fixed"},
            "Comment on #12 in octo/tool\nbody: Fixed",
            {"body": "Fixed"},
        ),
        # Beside the body instead of in it. It was left aside, and a yes changed nothing.
        (
            {"path": "/repos/octo/tool", "method": "PATCH", "description": "Better"},
            "Change the settings of octo/tool\ndescription: Better",
            {"description": "Better"},
        ),
        (
            {"endpoint": "/repos/octo/tool/issues/12", "method": "PATCH", "state": "closed"},
            "Close #12 in octo/tool\nstate: closed",
            {"state": "closed"},
        ),
    ],
)
def test_what_is_meant_for_github_reaches_it(sent, words, wire, tmp_path):
    fixed = tools.tidy_arguments("github_api", sent)
    ctx = tools.ToolContext(tmp_path, github_token="good")
    assert tools.call_problem("github_api", fixed, ctx) == ""
    assert permissions.describe_request("github_api", fixed) == words
    with patch.object(github, "_ask", side_effect=github.ToolError("sent")) as ask:
        tools.dispatch("github_api", fixed, ctx)
    assert ask.call_args.kwargs["json"] == wire


def test_nobody_is_asked_about_a_call_that_github_would_refuse(tmp_path):
    ctx = tools.ToolContext(tmp_path, github_token="good")
    for args, said in (
        ({"method": "POST", "body": {"title": "T"}}, "missing argument 'path'"),
        ({"method": "FETCH", "path": "/repos/octo/tool"}, "unsupported method: FETCH"),
        (
            {"method": "POST", "path": "/repos/octo/tool/issues", "body": "It crashes"},
            'body has to be an object, like {"title": "…"}',
        ),
    ):
        problem = tools.call_problem("github_api", args, ctx)
        assert problem.startswith("ERROR: ") and said in problem, problem
        assert tools.dispatch("github_api", args, ctx) == problem


def test_the_card_and_the_rules_know_which_repository_is_meant(clone, tmp_path):
    """A call that leaves the repository out goes to the folder's own, and one that writes it as an
    address goes there too. A deny rule for it covered neither."""
    state = AppState(workspace=clone, home=tmp_path, github_token="x", tool_groups={"github"})
    asked: list[dict] = []

    def ask(_name, args, _state):
        asked.append(args)
        return "yes"

    new = {"title": "Hi"}
    assert permissions.can_use_tool("gh_create_issue", new, state, ask)[0]
    assert permissions.describe_request("gh_create_issue", asked[0]) == "title: Hi\nrepo: octo/tool"

    rules = {"deny": ["gh_create_issue(octo/*)"], "allow": []}
    with patch.object(permissions, "effective_rules", lambda _state: rules):
        for args in (new, {**new, "repo": "https://github.com/octo/tool"}):
            allowed, why = permissions.can_use_tool("gh_create_issue", args, state, ask)
            assert not allowed and "denied by rule" in why


def test_nobody_is_asked_about_what_can_not_work(tmp_path):
    ctx = tools.ToolContext(tmp_path)
    assert "which repository?" in tools.call_problem("gh_create_issue", {"title": "Hi"}, ctx)
    write = {"method": "POST", "path": "/repos/octo/tool/issues"}
    assert "needs a GitHub access token" in tools.call_problem("github_api", write, ctx)
    assert tools.call_problem("github_api", {"path": "/repos/octo/tool"}, ctx) == ""
    untitled = {"repo": "octo/tool", "body": "It crashes"}
    assert "missing argument 'title'" in tools.call_problem("gh_create_issue", untitled, ctx)


def test_the_token_goes_to_github_alone(hub, tmp_path):
    said = _call("github_api", tmp_path, path="https://evil.example/repos/octo/tool")
    assert said.startswith("ERROR: refusing to send GitHub credentials to 'evil.example'")
    assert hub.asked == []


def test_every_github_step_has_words_of_its_own():
    """The chat said "Used gh get file"."""
    for name in tools.TOOL_GROUPS["github"]:
        assert tool_labels.is_known_tool(name), name
    comment = {"method": "POST", "path": "/repos/octo/tool/issues/12/comments"}
    about = engine._summarize_args("github_api", comment)
    assert tool_labels.step_name("github_api", about) + f" {about}" == (
        "On GitHub: Comment on #12 in octo/tool"
    )
    assert tool_labels.ask_title("github_api") == "Do this on GitHub?"
    assert tool_labels.always_label("github_api") == "doing anything on GitHub"
    assert engine._summarize_args("gh_get_issue", {"number": 12, "repo": "octo/tool"}) == (
        "#12 in octo/tool"
    )
