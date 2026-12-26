"""A GitHub of our own: the answers of api.github.com as its documentation shows them, on this computer."""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

DOCS = "https://docs.github.com/rest"


def person(login: str) -> dict:
    """With the addresses that make most of any answer."""
    base = f"https://api.github.com/users/{login}"
    links = "followers following gists starred subscriptions organizations repos events".split()
    return {
        "login": login,
        "id": 1,
        "node_id": "MDQ6VXNlcjE=",
        "avatar_url": f"https://avatars.githubusercontent.com/u/1?v=4&of={login}",
        "gravatar_id": "",
        "url": base,
        "html_url": f"https://github.com/{login}",
        **{f"{link}_url": f"{base}/{link}" for link in links},
        "type": "User",
        "site_admin": False,
    }


def issue(number: int, title: str, *, by: str | None = "ada", pull: bool = False, **more) -> dict:
    base = f"https://api.github.com/repos/octo/tool/issues/{number}"
    kind = "pull" if pull else "issues"
    return {
        "url": base,
        "repository_url": "https://api.github.com/repos/octo/tool",
        "labels_url": base + "/labels{/name}",
        "comments_url": base + "/comments",
        "events_url": base + "/events",
        "html_url": f"https://github.com/octo/tool/{kind}/{number}",
        "id": 1000 + number,
        "node_id": "I_kwDOA",
        "number": number,
        "title": title,
        "user": person(by) if by else None,
        "labels": [],
        "state": "open",
        "locked": False,
        "assignee": None,
        "assignees": [],
        "milestone": None,
        "comments": 0,
        "created_at": "2026-12-01T09:00:00Z",
        "updated_at": "2026-12-02T09:00:00Z",
        "closed_at": None,
        "author_association": "NONE",
        "body": None,
        **({"pull_request": {"url": base.replace("issues", "pulls")}} if pull else {}),
        **more,
    }


def file(path: str, data: bytes) -> dict:
    """What `/contents/` says of a file: nothing is in it from one megabyte on."""
    small = len(data) < 1_000_000
    return {
        "type": "file",
        "encoding": "base64" if small else "none",
        "size": len(data),
        "name": path.rsplit("/", 1)[-1],
        "path": path,
        "content": base64.encodebytes(data).decode() if small else "",
        "sha": "3d21ec53a331a6f037a91c368710b99387d012c1",
        "url": f"https://api.github.com/repos/octo/tool/contents/{path}",
        "html_url": f"https://github.com/octo/tool/blob/main/{path}",
        "download_url": f"https://raw.githubusercontent.com/octo/tool/main/{path}",
    }


class GitHub(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Talk)
        self.address = f"http://127.0.0.1:{self.server_port}"
        self.asked: list[dict] = []  # method, path, query, token and body of every request
        self.tokens = {"good": "ada"}
        self.files: dict[str, bytes] = {}
        self.issues: list[dict] = []
        self.comments: dict[int, list[dict]] = {}
        self.said: dict[tuple[str, str], tuple] = {}  # (method, path): (status, body, headers)
        self.silent = False

    def __enter__(self) -> GitHub:
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()


class _Talk(BaseHTTPRequestHandler):
    server: GitHub

    def answer(self, status: int, body: object, **headers: str) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_one(self) -> None:
        here, parts = self.server, urlsplit(self.path)
        query = {key: value[0] for key, value in parse_qs(parts.query).items()}
        length = int(self.headers.get("Content-Length") or 0)
        token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        body = json.loads(self.rfile.read(length)) if length else None
        path = parts.path
        here.asked.append({"method": self.command, "path": path, "query": query, "body": body})
        here.asked[-1]["token"] = token
        if here.silent:
            time.sleep(30)
            return
        missing = {"message": "Not Found", "documentation_url": DOCS, "status": "404"}
        if token and token not in here.tokens:
            self.answer(401, {"message": "Bad credentials", "documentation_url": DOCS})
        elif said := here.said.get((self.command, path)):
            self.answer(said[0], said[1], **(said[2] if len(said) > 2 else {}))
        elif path == "/user":
            self.answer(200, person(here.tokens[token]) | {"name": "Ada", "plan": None})
        elif path == "/repos/octo/tool":
            self.answer(200, {"full_name": "octo/tool", "private": False, "default_branch": "main"})
        elif path == "/repos/octo/tool/issues" and self.command == "GET":
            size, page = int(query.get("per_page", 30)), int(query.get("page", 1))
            more = {}
            if len(here.issues) > page * size:
                more["Link"] = f'<{here.address}{path}?page={page + 1}>; rel="next"'
            self.answer(200, here.issues[(page - 1) * size : page * size], **more)
        elif path == "/repos/octo/tool/issues":
            self.answer(201, issue(77, body["title"]))
        elif path.startswith("/repos/octo/tool/contents"):
            self.contents(path.removeprefix("/repos/octo/tool/contents").strip("/"), missing)
        elif path.startswith("/repos/octo/tool/issues/"):
            number, _, rest = path.removeprefix("/repos/octo/tool/issues/").partition("/")
            found = [one for one in here.issues if str(one["number"]) == number]
            if found and rest == "comments":
                self.answer(200, here.comments.get(int(number), []))
            else:
                self.answer(200 if found else 404, found[0] if found else missing)
        else:
            self.answer(404, missing)

    def contents(self, path: str, missing: dict) -> None:
        from urllib.parse import unquote

        files, path = self.server.files, unquote(path)
        if path in files:
            if "raw" in (self.headers.get("Accept") or ""):
                self.answer(200, files[path])
            else:
                self.answer(200, file(path, files[path]))
            return
        inside = f"{path}/" if path else ""
        rows = {}
        for name, data in files.items():
            if name.startswith(inside):
                first, deeper, _ = name.removeprefix(inside).partition("/")
                kind = {"type": "dir", "size": 0} if deeper else {"type": "file", "size": len(data)}
                rows[first] = {**file(inside + first, b""), "content": None, **kind}
        self.answer(200 if rows else 404, list(rows.values()) or missing)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = handle_one

    def log_message(self, *_said: object) -> None:
        pass
