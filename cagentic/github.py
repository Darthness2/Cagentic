"""GitHub: its REST API and the tools on top of it.

Uses a personal access token from config (`github.token`) or the GITHUB_TOKEN / GH_TOKEN env vars.
What GitHub refuses comes as JSON with "Not Found" or "Validation Failed" in it, and was passed on
like that. A repository may be named the way people have it at hand, as a web address, and isn't
needed at all in a folder that is a clone of one.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import posixpath
import re
import subprocess
import tempfile
import types
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlsplit

import requests

from . import documents, hang_up, processes, text_files, web, when
from .tools import MAX_OUTPUT_CHARS, ToolContext, ToolError, _count, _numbered, _truncate

logger = logging.getLogger(__name__)

API = "https://api.github.com"
UA = "cagentic/0.1"
_SECONDS = 60.0  # for one answer, all of it
_BIGGEST = 20_000_000  # bytes of a file

_WHERE = "Settings > Connections in the app, or /login github in the terminal"

# --------------------------------------------------------------- whose repository ----

_IN = r"([\w.-]+)/([\w.-]+)(/[^?#]*)?"
_ADDRESS = re.compile(
    rf"(?:\w+://)?(?:[^@/\s]+@)?(?:(?:www|api|ssh)\.)?github\.com(?::\d+)?[/:](?:repos/)?{_IN}",
    re.I,
)
# A name of one's own for it in ~/.ssh/config, which people with two accounts have.
_ALIAS = re.compile(rf"(?:ssh://)?[^@/\s]+@github[\w-]*[/:]{_IN}", re.I)
_NAME = re.compile(r"([\w.-]+)/([\w.-]+)/?")


def named(typed: Any) -> str:
    """ "owner/name" out of what was typed: that, the web address of anything in the repository, or
    what `git clone` takes. "" when it is none of them."""
    text = str(typed or "").strip().strip("<>\"'`")
    found = _ADDRESS.match(text) or _ALIAS.match(text) or _NAME.fullmatch(text)
    if not found:
        return ""
    owner, name = found[1], found[2].removesuffix(".git")
    return "" if {owner, name} & {"", ".", ".."} else f"{owner}/{name}"


def of_clone(root: Path) -> str:
    """The repository on GitHub that the folder is a clone of, "" when it isn't one."""
    from .git_tools import _run_git

    rc, out, _ = _run_git(["remote", "-v"], root)
    remotes = [line.split() for line in out.splitlines()] if rc == 0 else []
    # Not a folder on this computer, which can be a remote too: "../tool" reads like a name.
    found = {row[0]: named(row[1]) for row in remotes if len(row) > 1 and re.search("[:@]", row[1])}
    return found.get("origin") or found.get("upstream") or next(iter(found.values()), "")


def repository(args: dict, ctx: Any) -> str:
    """Which repository a call is about. Without one named, the project's or the folder's own."""
    typed = str(args.get("repo") or "").strip()
    if repo := named(typed):
        return repo
    here = named(ctx.default_repository) or of_clone(Path(ctx.root))
    if not typed and here:
        return here
    if not typed:
        raise ToolError(
            "which repository? The folder isn't a clone of one on GitHub, so give repo as "
            "owner/name. gh_list_repos lists the user's own"
        )
    if re.fullmatch(r"[\w.-]+", typed):  # "my repo tool"
        if here.lower().endswith(f"/{typed.lower()}"):
            return here
        if _token(ctx) and (login := _login(ctx)):
            return f"{login}/{typed}"
    elif re.match(r"\w+://|[^/\s]+@", typed):
        raise ToolError(f"{typed} is not a repository on github.com, and only those can be read")
    raise ToolError(f"'{typed}' names no repository. Give it as owner/name, like torvalds/linux")


def with_repository(args: dict, state: Any) -> dict:
    """The arguments with the repository that a call will go to, for the rules and for the card: one
    that leaves it out, or writes it as an address, goes there all the same."""
    ctx = types.SimpleNamespace(
        root=state.workspace,
        default_repository=state.default_repository,
        github_token=state.github_token,
        insecure_ssl=state.insecure_ssl,
    )
    try:
        return {**args, "repo": repository(args, ctx)}
    except ToolError:
        return args


def _login(ctx: Any) -> str:
    status, body = _request("GET", "/user", ctx)
    return str(body.get("login") or "") if status == 200 and isinstance(body, dict) else ""


# ------------------------------------------------------------------------ asking ----


def _token(ctx: Any) -> str | None:
    if ctx.github_token:
        return ctx.github_token
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def has_token(state: Any) -> bool:
    return bool(_token(state))


def account_here() -> str:
    """The token of the GitHub account that Git on this computer uses, or "".

    Most people who have something on GitHub are signed in here already, through GitHub Desktop,
    their editor or Git itself. Only asked for when somebody connects GitHub. None of the programs
    may open a window of its own or wait for an answer.
    """
    quiet = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GCM_INTERACTIVE": "never",
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
        "GH_PROMPT_DISABLED": "1",
    }

    def ask(name: str, *args: str, tell: str = "") -> str:
        if not (program := processes.program(name)):
            return ""
        try:
            done = subprocess.run(
                [program, *args],
                input=tell,
                capture_output=True,
                text=True,
                timeout=15,
                env=quiet,
                cwd=Path.home(),  # not in a repository, whose settings could name a program
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            logger.info("could not ask %s for the GitHub account", name, exc_info=True)
            return ""
        return done.stdout if done.returncode == 0 else ""

    if token := ask("gh", "auth", "token", "--hostname", "github.com").strip():
        return token if token.isascii() and not re.search(r"\s", token) else ""
    told = ask(
        "git",
        *("-c", "credential.interactive=false", "credential", "fill"),
        tell="protocol=https\nhost=github.com\n\n",
    )
    found = re.search(r"^password=(\S+)$", told, re.M)
    return found[1] if found else ""


def _headers(tok: str | None) -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "User-Agent": UA,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _need_token(ctx: ToolContext) -> str | None:
    if not _token(ctx):
        return f"ERROR: this needs a GitHub access token. The user adds one in {_WHERE}."
    return None


def _suppress_insecure_warnings() -> None:
    """Silence urllib3's InsecureRequestWarning — only called when a request
    actually opts out of TLS verification, so normal usage still warns."""
    try:
        from urllib3.exceptions import InsecureRequestWarning

        requests.packages.urllib3.disable_warnings(InsecureRequestWarning)  # type: ignore
    except Exception:
        logger.warning("could not disable urllib3 InsecureRequestWarning", exc_info=True)


def whose_token(token: str, insecure_ssl: bool = False) -> dict[str, str]:
    """Ask GitHub whose *token* this is: {"login": …}, or {"problem": …} when it refuses it.

    Empty without a clear answer, because being offline says nothing about the token.
    """
    if insecure_ssl:
        _suppress_insecure_warnings()
    # By the certificates of the computer, or a token was saved without a word about whose it is
    # wherever an antivirus program or an office reads https on its way.
    ask = requests.get if insecure_ssl else hang_up.get
    try:
        r = ask(f"{API}/user", headers=_headers(token), timeout=10, verify=not insecure_ssl)
        login = r.json().get("login") if r.status_code == 200 else None
    except (requests.RequestException, ValueError, AttributeError):
        logger.warning("could not ask GitHub about the token", exc_info=True)
        return {}
    if r.status_code == 401:
        return {
            "problem": "GitHub didn't accept this token. Check that you copied all of it, and that "
            "it hasn't expired."
        }
    return {"login": str(login)} if login else {}


# Hosts the Authorization header may be sent to. The raw github_api tool takes
# a caller-supplied path, and it accepts an absolute URL so GitHub's own
# pagination links work — but an absolute URL pointing anywhere else would post
# the user's Personal Access Token to that host. Since the "caller" here is a
# model that may be acting on text it read from a web page, restrict it.
_ALLOWED_API_HOSTS = frozenset({"api.github.com", "uploads.github.com"})


def _ask(method: str, path: str, ctx: Any, *, accept: str = "", **kw: Any) -> requests.Response:
    """One request and all of its answer. Raises ToolError, in words, when none comes."""
    if path.lower().startswith("http"):
        parsed = urlsplit(path)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _ALLOWED_API_HOSTS:
            raise ToolError(
                f"refusing to send GitHub credentials to {parsed.hostname or path!r}; "
                f"absolute URLs must be https on {' or '.join(sorted(_ALLOWED_API_HOSTS))}"
            )
        url = path
    else:
        url = f"{API}/{path.lstrip('/')}"
    headers = _headers(_token(ctx)) | ({"Accept": accept} if accept else {})
    reply, check = hang_up.current(), not ctx.insecure_ssl
    # Stop reaches it here, and the certificates of the computer count, as for a web page.
    with web._within(_SECONDS, check) as (session, call):
        try:
            return session.request(method, url, headers=headers, timeout=30, verify=check, **kw)
        except requests.RequestException as exc:
            if reply is not None and reply.ended:
                raise ToolError("not finished, because the reply was stopped.") from None
            if call.ended:
                raise ToolError("GitHub took too long to answer. Try again later") from None
            logger.warning("github: %s %s failed", method, url, exc_info=True)
            raise ToolError(web.describe_request_error(exc, url).removeprefix("ERROR: ")) from None


def _request(method: str, path: str, ctx: Any, **kw: Any) -> tuple[int, Any]:
    """The status and the body, or 0 and {"error": …} when there was no answer."""
    try:
        answer = _ask(method, path, ctx, **kw)
    except ToolError as exc:
        return 0, {"error": str(exc)}
    return answer.status_code, _body(answer)


def _body(answer: requests.Response) -> Any:
    try:
        return answer.json()
    except ValueError:
        return answer.text


def _json(path: str, ctx: Any, *, repo: str = "", what: str = "", **kw: Any) -> Any:
    """What GitHub has at *path*. Raises ToolError with what its refusal means."""
    answer = _ask("GET", path, ctx, **kw)
    if answer.status_code != 200:
        raise ToolError(_refusal(answer, ctx, repo, what))
    return _body(answer)


# ------------------------------------------------------------------ what a no means ----

_CODES = {
    "missing": "doesn't exist",
    "missing_field": "is missing",
    "invalid": "isn't valid",
    "already_exists": "is there already",
}


def _its_words(answer: requests.Response) -> str:
    """GitHub's own sentence, with what it found wrong with each field."""
    body = _body(answer)
    if not isinstance(body, dict):
        return ""
    said, found = " ".join(str(body.get("message") or "").split()).rstrip("."), []
    errors = body.get("errors")
    for one in errors if isinstance(errors, list) else [errors] if errors else []:
        if isinstance(one, dict) and not one.get("message"):
            code = str(one.get("code") or "")
            one = (
                f"{one.get('field') or one.get('resource') or 'something'} {_CODES.get(code, code)}"
            )
        words = one.get("message") if isinstance(one, dict) else one
        found.append(" ".join(str(words or "").split()).rstrip("."))
    if found and said.lower() in ("validation failed", "invalid request"):
        said = ""
    return ". ".join(part for part in [said, *found] if part)


def _refusal(answer: requests.Response, ctx: Any, repo: str = "", what: str = "") -> str:
    """Why GitHub said no, and what to do about it. *what* was asked for, in *repo*."""
    status, headers, said = answer.status_code, answer.headers, _its_words(answer)
    token, lower = _token(ctx), said.lower()
    if status == 401:
        return (
            "GitHub didn't accept the access token. It may have expired or been deleted. The user "
            f"puts in a new one in {_WHERE}"
        )
    if sso := re.search(r"url=(\S+)", headers.get("X-GitHub-SSO") or ""):
        return (
            "this organization wants the access token to be allowed in by its own sign-on first. "
            f"The user does that at {sso[1]}"
        )
    if status in (403, 429) and (
        headers.get("X-RateLimit-Remaining") == "0" or "rate limit" in lower
    ):
        return _too_often(headers, bool(token))
    if status == 403 and "not accessible by" in lower:
        needs = re.sub(r"_", " ", headers.get("X-Accepted-GitHub-Permissions") or "")
        needs = " or ".join(re.sub(r"=", ": ", one.strip()) for one in needs.split(";") if one)
        return (
            f"the access token may not do that{f' in {repo}' if repo else ''}. "
            + (f"It needs the permission '{needs}'. " if needs else "")
            + "The user can change that at https://github.com/settings/personal-access-tokens"
        )
    if status == 404 and repo:
        if lower not in ("", "not found"):  # "No commit found for the ref v9"
            return f"{repo}: {said}"
        if what and _request("GET", f"/repos/{repo}", ctx)[0] == 200:
            return f"there is no {what} in {repo}"
        if not token:
            return (
                f"there is no public repository {repo}. A private one can only be seen with an "
                f"access token, which the user adds in {_WHERE}"
            )
        has, wants = headers.get("X-OAuth-Scopes"), headers.get("X-Accepted-OAuth-Scopes") or "repo"
        if has is not None and not {*re.split(r"[ ,]+", has)} & {*re.split(r"[ ,]+", wants)}:
            why = f"It lacks the scope '{wants}': https://github.com/settings/tokens"
        else:
            why = (
                "One with chosen repositories sees only those: "
                "https://github.com/settings/personal-access-tokens"
            )
        return f"there is no repository {repo}, or the access token may not see it. {why}"
    if status == 404:
        return f"GitHub has nothing at {urlsplit(answer.url).path}, or the token may not see it"
    if status >= 500:
        return f"GitHub has a problem of its own right now ({status}). Try again in a few minutes"
    return f"GitHub said no: {said}" if said else f"GitHub said no (HTTP {status})"


def _too_often(headers: Any, token: bool) -> str:
    said = "GitHub takes no more requests from this computer for now"
    reset, wait = headers.get("X-RateLimit-Reset") or "", headers.get("Retry-After") or ""
    if headers.get("X-RateLimit-Remaining") == "0" and reset.isdigit():
        said = f"GitHub takes no more requests from here until {when.say(float(reset))}"
    elif wait.isdigit():
        said += f": try again in {_count(max(1, round(int(wait) / 60)), 'minute')}"
    if token:
        return said
    return f"{said}. With an access token it takes far more. The user adds one in {_WHERE}"


# ------------------------------------------------------------------------- tools ----


def _limit(args: dict, usual: int) -> int:
    try:
        return max(1, min(int(args.get("limit") or usual), 100))
    except (TypeError, ValueError):
        return usual


def _who(person: Any) -> str:
    """Accounts get deleted, and what they wrote stays."""
    return str(person.get("login") or "ghost") if isinstance(person, dict) else "ghost"


def _day(stamp: Any) -> str:
    return str(stamp or "")[:10]


def _pages(path: str, ctx: Any, repo: str, params: dict, most: int = 5) -> tuple[list[dict], bool]:
    """What a list has on its first *most* pages, and whether there is more."""
    rows: list[dict] = []
    for page in range(1, most + 1):
        answer = _ask("GET", path, ctx, params={**params, "per_page": 100, "page": page})
        if answer.status_code != 200:
            raise ToolError(_refusal(answer, ctx, repo))
        found = _body(answer)
        rows += [one for one in found if isinstance(one, dict)] if isinstance(found, list) else []
        if "next" not in answer.links:
            return rows, False
    return rows, True


def t_gh_whoami(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    body = _json("/user", ctx)
    plan = (body.get("plan") or {}).get("name") or "?"
    return f"login: {body.get('login')}\nname:  {body.get('name')}\nid:    {body.get('id')}\nplan:  {plan}"


def t_gh_list_repos(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    params = {
        "visibility": args.get("visibility") or "all",
        "sort": args.get("sort") or "updated",
        "per_page": _limit(args, 30),
    }
    rows = [
        f"{r['full_name']:<50} {('private' if r.get('private') else 'public '):<8} {r.get('description') or ''}"
        for r in _json("/user/repos", ctx, params=params)
    ]
    return _truncate("\n".join(rows) if rows else "(no repos)")


def t_gh_get_repo(args: dict, ctx: ToolContext) -> str:
    repo = repository(args, ctx)
    body = _json(f"/repos/{repo}", ctx, repo=repo)
    keep = [
        "full_name",
        "description",
        "default_branch",
        "private",
        "fork",
        "archived",
        "language",
        "stargazers_count",
        "open_issues_count",
        "html_url",
    ]
    return "\n".join(f"{k}: {body[k]}" for k in keep if body.get(k) is not None)


_IN_REPO = re.compile(r"/(?:blob|tree|raw|edit)/([^/]+)/?(.*)")


def t_gh_get_file(args: dict, ctx: ToolContext) -> str:
    typed, ref = str(args.get("path") or "").strip(), str(args.get("ref") or "").strip()
    address = _ADDRESS.match(typed) if "github" in typed.lower() else None
    if address and (inside := _IN_REPO.match(address[3] or "")):
        args, typed = {**args, "repo": typed}, unquote(inside[2])
        ref = ref or unquote(inside[1])
    repo = repository(args, ctx)
    path = posixpath.normpath("/" + typed.replace("\\", "/")).strip("/")
    # Encode each path segment so spaces / special chars don't corrupt the URL,
    # but keep the directory separators (safe="/").
    where = f"/repos/{repo}/contents/{quote(path, safe='/')}"
    at = f" at '{ref}'" if ref else ""
    what, params = f"'{path}'{at}", {"ref": ref} if ref else None
    body = _json(where, ctx, repo=repo, what=what, params=params)
    if isinstance(body, list):
        return _folder(path or "/", repo, body)
    if body.get("type") == "submodule":
        return f"{path} is a repository of its own: {body.get('submodule_git_url')}"
    if body.get("type") == "symlink":
        return f"{path} is a link to {body.get('target')}"
    size, page = int(body.get("size") or 0), str(body.get("html_url") or "")
    if size > _BIGGEST:
        raise ToolError(f"too big to read from here: {path} ({size // 1_000_000} MB). See {page}")
    data = b""
    if body.get("encoding") == "base64":
        try:
            data = base64.b64decode(str(body.get("content") or ""))
        except binascii.Error:
            raise ToolError(f"what GitHub sent of {path} can't be read") from None
    elif size:  # from 1 MB on GitHub leaves the text out, and the file passed for an empty one
        answer = _ask("GET", where, ctx, accept="application/vnd.github.raw+json", params=params)
        if answer.status_code != 200:
            raise ToolError(_refusal(answer, ctx, repo, what))
        data = answer.content
    try:
        return _part(f"{path} in {repo}{at}", _text(path, data), args)
    except documents.DocumentError as exc:
        raise ToolError(f"{str(exc).rstrip('.')}: {path}. The user can open it at {page}") from None


def _folder(path: str, repo: str, rows: list[dict]) -> str:
    folders = sorted(f"{row['name']}/" for row in rows if row.get("type") == "dir")
    files = sorted(
        f"{row['name']}  ({int(row.get('size') or 0):,} bytes)"
        for row in rows
        if row.get("type") != "dir"
    )
    inside = f"{len(rows)} {'entry' if len(rows) == 1 else 'entries'}"
    return _truncate("\n".join([f"{path} in {repo}  ({inside})", *folders, *files]))


def _text(path: str, data: bytes) -> str:
    """The text of a file, taken out of a document where it is one. DocumentError without any."""
    name = Path(path)
    if documents.is_document(name):
        with tempfile.TemporaryDirectory(prefix="cagentic-") as folder:
            copy = Path(folder) / f"document{name.suffix}"
            copy.write_bytes(data)
            return documents.extract_text(copy, most=None)
    if text_files.detect(data) is None:
        raise documents.DocumentError(f"not a text file ({len(data):,} bytes)")
    return text_files.decode(data)


def _part(title: str, text: str, args: dict) -> str:
    """The lines asked for, or as many as fit, the way read_file shows them."""
    lines = [line.rstrip("\r\n") for line in text_files.split_lines(text)]
    total = len(lines)
    try:
        start = max(1, int(args.get("start_line") or 1))
        end = min(total, int(args.get("end_line") or total))
    except (TypeError, ValueError):
        start, end = 1, total
    if not total:
        return f"{title}  (empty file)"
    if start > total:
        return f"ERROR: it has only {_count(total, 'line')}, so there is no line {start}"
    body, last = _numbered(lines[start - 1 : max(start, end)], start)
    whole = start == 1 and last == total
    said = _count(total, "line") if whole else f"lines {start}-{last} of {total:,}"
    more = f"\n[There is more. Read on with start_line={last + 1}.]" if last < end else ""
    return f"{title}  ({said})\n{body}{more}"


def _row(one: dict, more: str = "") -> str:
    labels = ", ".join(
        str(tag.get("name")) for tag in one.get("labels") or [] if isinstance(tag, dict)
    )
    talk = int(one.get("comments") or 0)
    about = [_who(one.get("user")), *([more] if more else []), *([labels] if labels else [])]
    about += [_count(talk, "comment")] if talk else []
    return f"#{one['number']:<5} [{one['state']:<6}] {one['title']}  ({'; '.join(about)})"


def t_gh_list_issues(args: dict, ctx: ToolContext) -> str:
    repo, limit = repository(args, ctx), _limit(args, 30)
    # The list has the pull requests in it too. One page of it was all pull requests in a busy
    # repository, and the answer was "(no issues)".
    issues: list[dict] = []
    looked, page = 0, 1
    more = True
    while more and len(issues) <= limit and page <= 10:
        answer = _ask(
            "GET",
            f"/repos/{repo}/issues",
            ctx,
            params={"state": args.get("state") or "open", "per_page": 100, "page": page},
        )
        if answer.status_code != 200:
            raise ToolError(_refusal(answer, ctx, repo))
        found = [one for one in _body(answer) if isinstance(one, dict)]
        issues += [one for one in found if "pull_request" not in one]
        looked, page, more = looked + len(found), page + 1, "next" in answer.links
    rows = [_row(one) for one in issues[:limit]]
    if len(issues) > limit:
        rows.append(f"[These are the newest {limit}. limit=100 shows more.]")
    elif more:
        rows.append(f"[Only the newest {looked} issues and pull requests were looked through.]")
    return _truncate("\n".join(rows) if issues else "\n".join(["(no issues)", *rows]))


def _title(args: dict) -> str:
    if title := str(args.get("title") or "").strip():
        return title
    raise ToolError("missing argument 'title': what the issue is called")


def t_gh_create_issue(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    title, repo = _title(args), repository(args, ctx)
    new = {"title": title, "body": args.get("body") or "", "labels": args.get("labels") or []}
    if not ctx.confirm("create GitHub issue", f"{repo}: {title!r}"):
        return "ERROR: user denied"
    answer = _ask("POST", f"/repos/{repo}/issues", ctx, json=new)
    if answer.status_code != 201:
        raise ToolError(f"{_refusal(answer, ctx, repo)}. No issue was created")
    made = _body(answer)
    return f"OK: created #{made.get('number')} in {repo}\n{made.get('html_url')}"


def _number(args: dict, ctx: ToolContext) -> tuple[str, int]:
    """(repository, number) of an issue or pull request: 12, "#12", or its web address."""
    said = str(args.get("number") or "").strip()
    for typed in (said, str(args.get("repo") or "")):
        address = _ADDRESS.match(typed) if "github" in typed.lower() else None
        if address and (inside := re.match(r"/(?:issues|pulls?)/(\d+)", address[3] or "")):
            return repository({"repo": typed}, ctx), int(inside[1])
    digits = re.search(r"\d+", said)
    if not digits:
        raise ToolError("missing argument 'number': the number of the issue or pull request")
    return repository(args, ctx), int(digits[0])


def t_gh_get_issue(args: dict, ctx: ToolContext) -> str:
    """An issue or a pull request, with what was said under it."""
    repo, number = _number(args, ctx)
    one = _json(
        f"/repos/{repo}/issues/{number}", ctx, repo=repo, what=f"issue or pull request {number}"
    )
    talk = int(one.get("comments") or 0)
    labels = ", ".join(str(tag.get("name")) for tag in one.get("labels") or [])
    people = ", ".join(_who(person) for person in one.get("assignees") or [])
    lines = [
        f"{one.get('title')}  ({one.get('state')}, {_count(talk, 'comment')})",
        f"{'pull request' if one.get('pull_request') else 'issue'} #{number} in {repo}, by "
        f"{_who(one.get('user'))} on {_day(one.get('created_at'))}"
        + (f", closed on {_day(one.get('closed_at'))}" if one.get("closed_at") else ""),
        *([f"labels: {labels}"] if labels else []),
        *([f"assigned to: {people}"] if people else []),
        str(one.get("html_url")),
        "",
        str(one.get("body") or "(no text)").replace("\r\n", "\n").strip(),
    ]
    if talk:
        comments, more = _pages(f"/repos/{repo}/issues/{number}/comments", ctx, repo, {})
        for said in comments:
            text = str(said.get("body") or "").replace("\r\n", "\n").strip()
            lines += [
                "",
                f"--- {_who(said.get('user'))} on {_day(said.get('created_at'))} ---",
                text,
            ]
        if more:
            lines += ["", f"[Only the first {len(comments)} comments are here.]"]
    return _truncate("\n".join(lines))


def t_gh_list_pulls(args: dict, ctx: ToolContext) -> str:
    repo = repository(args, ctx)
    params = {"state": args.get("state") or "open", "per_page": _limit(args, 30)}
    rows = [
        _row(p, f"into {(p.get('base') or {}).get('ref')}")
        for p in _json(f"/repos/{repo}/pulls", ctx, repo=repo, params=params)
    ]
    return _truncate("\n".join(rows) if rows else "(no pull requests)")


def t_gh_get_pull(args: dict, ctx: ToolContext) -> str:
    """A pull request and what it changes."""
    repo, number = _number(args, ctx)
    path = f"/repos/{repo}/pulls/{number}"
    body = _json(path, ctx, repo=repo, what=f"pull request {number}")
    state = (
        "merged" if body.get("merged") else "a draft" if body.get("draft") else body.get("state")
    )
    lines = [
        f"{body.get('title')}  ({state}, {_count(int(body.get('changed_files') or 0), 'file')})",
        f"pull request #{number} in {repo}, by {_who(body.get('user'))} on "
        f"{_day(body.get('created_at'))}",
        f"from {(body.get('head') or {}).get('label')} into {(body.get('base') or {}).get('ref')}, "
        f"+{body.get('additions')} -{body.get('deletions')}, mergeable: {body.get('mergeable')}",
        str(body.get("html_url")),
        "",
        str(body.get("body") or "(no text)").replace("\r\n", "\n").strip(),
        "",
    ]
    files, more = _pages(f"{path}/files", ctx, repo, {}, most=1)
    lines += [
        f"{f.get('status')}: {f.get('filename')} +{f.get('additions')} -{f.get('deletions')}"
        for f in files
    ]
    if more:
        lines.append(f"[Only the first {len(files)} files are here.]")
    left = MAX_OUTPUT_CHARS - len("\n".join(lines)) - 200
    for number_of, changed in enumerate(files):
        patch = f"\n--- {changed.get('filename')} ---\n{changed.get('patch') or '(not text, or too long)'}"
        if len(patch) > left:
            lines.append(
                f"\n[The changes of {_count(len(files) - number_of, 'more file')} don't fit here.]"
            )
            break
        lines.append(patch)
        left -= len(patch)
    return _truncate("\n".join(lines))


def t_gh_search_code(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    q = str(args.get("query") or "").strip()
    if not q:
        return "ERROR: missing argument 'query': what to look for"
    if "repo:" not in q and (args.get("repo") or ctx.default_repository):
        q = f"{q} repo:{repository(args, ctx)}"
    body = _json("/search/code", ctx, params={"q": q, "per_page": _limit(args, 20)})
    rows = [f"{it['repository']['full_name']}  {it['path']}" for it in body.get("items") or []]
    return _truncate("\n".join(rows) if rows else "(no matches)")


# ---------------------------------------------------------------- the rest of the API ----


def _call(args: dict) -> tuple[str, str, Any]:
    """(method, path, body) of a raw call. A web address stands for the same thing in the API."""
    method = str(args.get("method") or "GET").strip().upper()
    path, body = str(args.get("path") or "").strip(), args.get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            pass
    page = re.match(r"https?://(?:www\.)?github\.com/([\w.-]+/[\w.-]+)(/[^?#]*)?$", path, re.I)
    if page:
        path = f"/repos/{page[1]}{(page[2] or '').replace('/pull/', '/pulls/')}"
    if not path.lower().startswith("http"):
        path = "/" + path.lstrip("/")
    if isinstance(body, str) and re.search(r"/comments(?:/\d+)?$", path):
        body = {"body": body}  # the text of a comment is called that as well
    beside = {k: v for k, v in args.items() if k not in ("method", "path", "body")}
    if beside and (body is None or isinstance(body, dict)):
        # "state": "closed" next to the path. It was left aside, and a yes closed nothing.
        body = {**beside, **(body or {})}
    return method, path, body


def _not_a_call(method: str, path: str, body: Any) -> str:
    """What is wrong with a raw call before GitHub hears of it, or ""."""
    if method not in ("GET", "POST", "PATCH", "PUT", "DELETE"):
        return f"ERROR: unsupported method: {method}"
    if path == "/":
        return "ERROR: missing argument 'path', for example /repos/owner/name/labels"
    if isinstance(body, str):
        return 'ERROR: body has to be an object, like {"title": "…"}, with what this call takes'
    return ""


def _brief(value: Any) -> Any:
    """An answer without its addresses in the API and its empty fields. They were nine tenths of
    it, and the text of an issue came after the end of what fits."""
    if isinstance(value, list):
        return [_brief(one) for one in value]
    if not isinstance(value, dict):
        return value
    if "login" in value and "gravatar_id" in value and "bio" not in value:
        return value["login"]
    kept = {}
    for key, one in value.items():
        there = isinstance(one, str) and one.startswith((API, "https://api.github.com/"))
        if not there and key not in ("_links", "node_id", "gravatar_id", "avatar_url"):
            kept[key] = _brief(one)
    return {key: one for key, one in kept.items() if one not in (None, "", [], {})}


def t_github_api(args: dict, ctx: ToolContext) -> str:
    """Raw GitHub API call — escape hatch."""
    method, path, body = _call(args)
    if wrong := _not_a_call(method, path, body):
        return wrong
    if method != "GET":
        if not ctx.confirm("GitHub API write", f"{method} {path}"):
            return "ERROR: user denied"
    kw: dict[str, Any] = {}
    if body is not None and method != "GET":
        kw["json"] = body
    elif method == "GET" and isinstance(body, dict):
        kw["params"] = body
    answer = _ask(method, path, ctx, **kw)
    if answer.status_code >= 400:
        inside = re.match(r"(?:https://[^/]+)?/repos/([^/]+/[^/?]+)(/[^?]*)?", path)
        what = (
            f"{inside[2].strip('/')}, or the token may not change it"
            if inside and inside[2]
            else ""
        )
        raise ToolError(_refusal(answer, ctx, inside[1] if inside else "", what))
    said = _brief(_body(answer))
    text = said if isinstance(said, str) else json.dumps(said, indent=1, ensure_ascii=False)
    if "next" in answer.links:
        page = dict(parse_qsl(urlsplit(answer.links["next"]["url"]).query)).get("page")
        text += f"\n[There is more: page={page}.]" if page else ""
    return _truncate(f"HTTP {answer.status_code}\n{text or '(done)'}")


def problem(name: str, args: dict, ctx: ToolContext) -> str:
    """Why a call can't work whatever the person answers, or "". Asked before they are."""
    try:
        if name == "gh_create_issue":
            _title(args)
            repository(args, ctx)
        else:
            call = _call(args)
            if (wrong := _not_a_call(*call)) or call[0] == "GET":
                return wrong
    except ToolError as exc:
        return f"ERROR: {exc}"
    return _need_token(ctx) or ""


# (method, the path within a repository, what it does). For the card that asks for a yes.
_DOES: tuple[tuple[str, str, str], ...] = (
    ("POST", r"/issues", "Create an issue in {repo}"),
    ("POST", r"/issues/(\d+)/comments", "Comment on #{0} in {repo}"),
    ("PATCH", r"/issues/comments/\d+", "Change a comment in {repo}"),
    ("DELETE", r"/issues/comments/\d+", "Delete a comment in {repo}"),
    ("PATCH", r"/(?:issues|pulls)/(\d+)", "{closes} #{0} in {repo}"),
    ("POST", r"/issues/(\d+)/labels", "Put labels on #{0} in {repo}"),
    ("POST", r"/pulls", "Open a pull request in {repo}"),
    ("PUT", r"/pulls/(\d+)/merge", "Merge pull request #{0} in {repo}"),
    ("POST", r"/pulls/(\d+)/reviews", "Review pull request #{0} in {repo}"),
    ("PUT", r"/contents/(.+)", "Save the file {0} in {repo}"),
    ("DELETE", r"/contents/(.+)", "Delete the file {0} in {repo}"),
    ("DELETE", r"/git/refs/heads/(.+)", "Delete the branch {0} in {repo}"),
    ("POST", r"/releases", "Make a release in {repo}"),
    ("DELETE", r"/releases/\d+", "Delete a release in {repo}"),
    ("PATCH", r"", "Change the settings of {repo}"),
    ("DELETE", r"", "Delete the whole repository {repo}"),
    ("GET", r"(.*)", "Only read {repo}{0}"),
)


def in_words(args: dict) -> tuple[str, dict]:
    """(what a raw call does, what is sent along), for a person who has to say yes to it.

    The card said "method: PUT, path: /repos/octo/tool/pulls/5/merge".
    """
    method, path, body = _call(args)
    sent = dict(body) if isinstance(body, dict) else {"sent along": body} if body else {}
    where = re.fullmatch(r"(?:https://[^/]+)?/repos/([^/]+/[^/?]+)([^?]*?)/?(?:\?.*)?", path)
    repo, inside = where.groups() if where else ("", "")
    for verb, pattern, words in _DOES if repo else ():
        if verb != method or not (found := re.fullmatch(pattern, inside)):
            continue
        closes = {"closed": "Close", "open": "Open again"}.get(str(sent.get("state")), "Change")
        if "/contents/" in path and isinstance(sent.get("content"), str):
            sent["content"] = _written(sent["content"])
        return words.format(*map(unquote, found.groups()), repo=repo, closes=closes), sent
    if (method, path) == ("POST", "/user/repos"):
        return f"Create a {'private' if sent.get('private') else 'public'} repository", sent
    return f"{method} {path}", sent


def _written(content: str) -> str:
    """A file on its way to GitHub, which wants it in base64, as the person can read it."""
    try:
        data = base64.b64decode(content, validate=False)
    except (binascii.Error, ValueError):
        return content
    return f"({len(data):,} bytes)" if text_files.detect(data) is None else text_files.decode(data)


GITHUB_TOOLS = {
    "gh_whoami": t_gh_whoami,
    "gh_list_repos": t_gh_list_repos,
    "gh_get_repo": t_gh_get_repo,
    "gh_get_file": t_gh_get_file,
    "gh_list_issues": t_gh_list_issues,
    "gh_get_issue": t_gh_get_issue,
    "gh_create_issue": t_gh_create_issue,
    "gh_list_pulls": t_gh_list_pulls,
    "gh_get_pull": t_gh_get_pull,
    "gh_search_code": t_gh_search_code,
    "github_api": t_github_api,
}


GITHUB_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "gh_whoami",
            "description": "Show the authenticated GitHub user.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_list_repos",
            "description": "List repositories the user has access to.",
            "parameters": {
                "type": "object",
                "properties": {
                    "visibility": {"type": "string", "enum": ["all", "public", "private"]},
                    "sort": {
                        "type": "string",
                        "enum": ["created", "updated", "pushed", "full_name"],
                    },
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_get_repo",
            "description": "Get metadata for a repository (owner/name).",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "owner/name or its web address. Left out: the one the "
                        "working folder is a clone of. The same for the other tools.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_get_file",
            "description": "Read a file of a GitHub repo, or list a folder of it. ref: a branch, tag or commit. start_line and end_line read a part.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                    "ref": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_list_issues",
            "description": "List the issues of a repo, newest first, without pull requests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_get_issue",
            "description": "Read one issue or pull request by its number, with the comments under it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "number": {"type": "integer"},
                },
                "required": ["number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_create_issue",
            "description": "Create an issue. Requires user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_list_pulls",
            "description": "List pull requests for a repo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_get_pull",
            "description": "Read a pull request and what it changes, file by file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "number": {"type": "integer"},
                },
                "required": ["number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_search_code",
            "description": "Search code across GitHub, or in one repo. Use the GitHub search query syntax.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "repo": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_api",
            "description": "Any other call of the GitHub REST API: comment (POST /repos/o/r/issues/5/comments), close, open or merge a pull request, labels, releases. Asks the user first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": ["GET", "POST", "PATCH", "PUT", "DELETE"]},
                    "path": {
                        "type": "string",
                        "description": "API path like /repos/owner/name/labels",
                    },
                    "body": {
                        "type": "object",
                        "description": "JSON body for non-GET; query params for GET.",
                    },
                },
                "required": ["path"],
            },
        },
    },
]
