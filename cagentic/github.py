"""GitHub REST API helpers + tool implementations.

Uses a Personal Access Token from config (`github.token`) or the
GITHUB_TOKEN / GH_TOKEN env vars. All tools that mutate (create issue,
raw POST/PATCH/DELETE) go through ToolContext.confirm().
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any
from urllib.parse import quote

import requests

from .tools import ToolContext, _truncate

logger = logging.getLogger(__name__)


def _repo(args: dict, ctx: ToolContext) -> str:
    repo = args.get("repo") or ctx.default_repository
    if not repo:
        raise ValueError("repo is required when the session has no repository project")
    return str(repo)


def _suppress_insecure_warnings() -> None:
    """Silence urllib3's InsecureRequestWarning — only called when a request
    actually opts out of TLS verification, so normal usage still warns."""
    try:
        from urllib3.exceptions import InsecureRequestWarning

        requests.packages.urllib3.disable_warnings(InsecureRequestWarning)  # type: ignore
    except Exception:
        logger.warning("could not disable urllib3 InsecureRequestWarning", exc_info=True)


API = "https://api.github.com"
UA = "cagentic/0.1"


def _token(ctx: ToolContext) -> str | None:
    if ctx.github_token:
        return ctx.github_token
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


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
        return (
            "ERROR: no GitHub access token. The user adds one in Settings > Tools > GitHub in the "
            "app, with /login github in the terminal, or as GITHUB_TOKEN."
        )
    return None


def whose_token(token: str, insecure_ssl: bool = False) -> dict[str, str]:
    """Ask GitHub whose *token* this is: {"login": …}, or {"problem": …} when it refuses it.

    Empty without a clear answer, because being offline says nothing about the token.
    """
    if insecure_ssl:
        _suppress_insecure_warnings()
    try:
        r = requests.get(
            f"{API}/user", headers=_headers(token), timeout=10, verify=not insecure_ssl
        )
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


def _request(method: str, path: str, ctx: ToolContext, **kw) -> tuple[int, Any]:
    if path.startswith("http"):
        from urllib.parse import urlparse

        parsed = urlparse(path)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _ALLOWED_API_HOSTS:
            return 0, {
                "error": (
                    f"refusing to send GitHub credentials to {parsed.hostname or path!r}; "
                    f"absolute URLs must be https on {' or '.join(sorted(_ALLOWED_API_HOSTS))}"
                )
            }
    url = path if path.startswith("http") else f"{API}{path}"
    if ctx.insecure_ssl:
        kw.setdefault("verify", False)
        _suppress_insecure_warnings()
    try:
        r = requests.request(method, url, headers=_headers(_token(ctx)), timeout=30, **kw)
    except requests.RequestException as e:
        # Same treatment as web_fetch: one actionable line, traceback to the
        # log file, never the raw urllib3 chain.
        from .tools import describe_request_error

        logger.warning("github: %s %s failed", method, url, exc_info=True)
        return 0, {"error": describe_request_error(e, url).removeprefix("ERROR: ")}
    try:
        body = r.json()
    except ValueError:
        body = r.text
    return r.status_code, body


def _fmt(status: int, body: Any, limit: int = 6000) -> str:
    if status == 0:
        return f"ERROR: network: {body.get('error') if isinstance(body, dict) else body}"
    text = json.dumps(body, indent=2) if not isinstance(body, str) else body
    prefix = f"HTTP {status}\n"
    if status >= 400:
        return f"ERROR: {prefix}{_truncate(text, limit)}"
    return _truncate(prefix + text, limit)


# ---------- tools ----------


def t_gh_whoami(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    status, body = _request("GET", "/user", ctx)
    if status == 200 and isinstance(body, dict):
        return f"login: {body.get('login')}\nname:  {body.get('name')}\nid:    {body.get('id')}\nplan:  {body.get('plan', {}).get('name', '?')}"
    return _fmt(status, body)


def t_gh_list_repos(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    visibility = args.get("visibility", "all")
    sort = args.get("sort", "updated")
    per_page = min(int(args.get("limit", 30)), 100)
    status, body = _request(
        "GET",
        "/user/repos",
        ctx,
        params={"visibility": visibility, "sort": sort, "per_page": per_page},
    )
    if status != 200 or not isinstance(body, list):
        return _fmt(status, body)
    rows = [
        f"{r['full_name']:<50} {('private' if r.get('private') else 'public '):<8} {r.get('description') or ''}"
        for r in body
    ]
    return _truncate("\n".join(rows) if rows else "(no repos)")


def t_gh_get_repo(args: dict, ctx: ToolContext) -> str:
    repo = _repo(args, ctx)
    status, body = _request("GET", f"/repos/{repo}", ctx)
    if status == 200 and isinstance(body, dict):
        keep = [
            "full_name",
            "description",
            "default_branch",
            "private",
            "fork",
            "language",
            "stargazers_count",
            "open_issues_count",
            "html_url",
        ]
        return "\n".join(f"{k}: {body.get(k)}" for k in keep)
    return _fmt(status, body)


def t_gh_get_file(args: dict, ctx: ToolContext) -> str:
    import base64

    repo = _repo(args, ctx)
    path = args["path"]
    ref = args.get("ref")
    params = {"ref": ref} if ref else None
    # Encode each path segment so spaces / special chars don't corrupt the URL,
    # but keep the directory separators (safe="/").
    enc_path = quote(path, safe="/")
    status, body = _request("GET", f"/repos/{repo}/contents/{enc_path}", ctx, params=params)
    if status == 200 and isinstance(body, dict) and body.get("type") == "file":
        try:
            data = base64.b64decode(body.get("content", "")).decode("utf-8", errors="replace")
        except Exception as e:
            return f"ERROR: decode failed: {e}"
        return _truncate(f"{repo}:{path}@{ref or body.get('sha', '')[:7]}\n{data}")
    return _fmt(status, body)


def t_gh_list_issues(args: dict, ctx: ToolContext) -> str:
    repo = _repo(args, ctx)
    state = args.get("state", "open")
    per_page = min(int(args.get("limit", 30)), 100)
    status, body = _request(
        "GET", f"/repos/{repo}/issues", ctx, params={"state": state, "per_page": per_page}
    )
    if status != 200 or not isinstance(body, list):
        return _fmt(status, body)
    rows = []
    for it in body:
        if "pull_request" in it:
            continue
        rows.append(f"#{it['number']:<5} [{it['state']:<6}] {it['title']}  ({it['user']['login']})")
    return _truncate("\n".join(rows) if rows else "(no issues)")


def t_gh_create_issue(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    repo = _repo(args, ctx)
    title = args["title"]
    body = args.get("body", "")
    labels = args.get("labels") or []
    if not ctx.confirm("create GitHub issue", f"{repo}: {title!r}"):
        return "ERROR: user denied"
    status, resp = _request(
        "POST", f"/repos/{repo}/issues", ctx, json={"title": title, "body": body, "labels": labels}
    )
    if status == 201 and isinstance(resp, dict):
        return f"OK: created {resp.get('html_url')}"
    return _fmt(status, resp)


def t_gh_list_pulls(args: dict, ctx: ToolContext) -> str:
    repo = _repo(args, ctx)
    state = args.get("state", "open")
    per_page = min(int(args.get("limit", 30)), 100)
    status, body = _request(
        "GET", f"/repos/{repo}/pulls", ctx, params={"state": state, "per_page": per_page}
    )
    if status != 200 or not isinstance(body, list):
        return _fmt(status, body)
    rows = [
        f"#{p['number']:<5} [{p['state']:<6}] {p['title']}  ({p['user']['login']} → {p['base']['ref']})"
        for p in body
    ]
    return _truncate("\n".join(rows) if rows else "(no PRs)")


def t_gh_get_pull(args: dict, ctx: ToolContext) -> str:
    repo = _repo(args, ctx)
    number = int(args["number"])
    status, body = _request("GET", f"/repos/{repo}/pulls/{number}", ctx)
    if status == 200 and isinstance(body, dict):
        keep = [
            "number",
            "title",
            "state",
            "merged",
            "mergeable",
            "base",
            "head",
            "additions",
            "deletions",
            "changed_files",
            "html_url",
        ]
        out = []
        for k in keep:
            v = body.get(k)
            if isinstance(v, dict) and "ref" in v:
                v = v["ref"]
            out.append(f"{k}: {v}")
        out.append("---")
        out.append((body.get("body") or "")[:2000])
        return "\n".join(out)
    return _fmt(status, body)


def t_gh_search_code(args: dict, ctx: ToolContext) -> str:
    err = _need_token(ctx)
    if err:
        return err
    q = args["query"]
    if ctx.default_repository and "repo:" not in q:
        q = f"{q} repo:{ctx.default_repository}"
    per_page = min(int(args.get("limit", 20)), 100)
    status, body = _request("GET", "/search/code", ctx, params={"q": q, "per_page": per_page})
    if status != 200 or not isinstance(body, dict):
        return _fmt(status, body)
    items = body.get("items", [])
    rows = [f"{it['repository']['full_name']}  {it['path']}" for it in items]
    return _truncate("\n".join(rows) if rows else "(no matches)")


def t_github_api(args: dict, ctx: ToolContext) -> str:
    """Raw GitHub API call — escape hatch."""
    method = args.get("method", "GET").upper()
    path = args["path"]
    body = args.get("body")
    if method not in ("GET", "POST", "PATCH", "PUT", "DELETE"):
        return f"ERROR: unsupported method: {method}"
    if method != "GET":
        if not ctx.confirm("GitHub API write", f"{method} {path}"):
            return "ERROR: user denied"
    kw: dict[str, Any] = {}
    if body is not None and method != "GET":
        kw["json"] = body
    elif method == "GET" and isinstance(body, dict):
        kw["params"] = body
    status, resp = _request(method, path, ctx, **kw)
    return _fmt(status, resp)


GITHUB_TOOLS = {
    "gh_whoami": t_gh_whoami,
    "gh_list_repos": t_gh_list_repos,
    "gh_get_repo": t_gh_get_repo,
    "gh_get_file": t_gh_get_file,
    "gh_list_issues": t_gh_list_issues,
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
                    "repo": {"type": "string", "description": "owner/name"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_get_file",
            "description": "Read a file from a GitHub repo at an optional ref (branch/tag/sha).",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                    "ref": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh_list_issues",
            "description": "List issues in a repo (excludes PRs).",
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
            "description": "Get details on a pull request.",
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
            "description": "Search code across GitHub. Use the GitHub search query syntax.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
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
            "description": "Raw GitHub REST API call — escape hatch for endpoints not covered by other tools. Non-GET requires approval.",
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
