"""Local git — status, diff, log, and commit.

Git was the largest hole in the coding surface: the model could read and edit a
repository all day and then had no way to see what it had changed as a whole, or
to record it. The only route was `run_bash("git ...")`, which asks for approval
on every invocation and gives the model a raw terminal blob to parse.

Scope is deliberately local and non-destructive. Anything that rewrites history
or talks to a remote — push, fetch, reset, rebase, checkout — is absent, not
forgotten: those stay in `run_bash`, where the approval prompt spells out the
command and the sandbox's network denial makes reaching a remote an explicit,
visible decision. The tools here cannot lose committed work.

`git_status`, `git_diff` and `git_log` are read-only and never prompt.
`git_commit` mutates and goes through the permission gate like any other write.

The workspace can be a folder inside a bigger repository. Every path here, in and
out, is relative to the workspace, the same as in every other tool, and changes
outside it are counted but not shown.
"""

from __future__ import annotations

import os
import posixpath
import subprocess
from pathlib import Path

from .tools import NO_WINDOW, PathEscapeError, ToolContext, _resolve_contained, _truncate_ends

# Long enough for a real review diff, short enough not to swallow the context
# window when the model asks for the whole working tree at once.
MAX_DIFF_CHARS = 20000
GIT_TIMEOUT = 30
# A commit runs the repository's own hooks, and a hook that lints or tests takes minutes.
# Killing it halfway leaves index.lock behind, which blocks every later commit.
COMMIT_TIMEOUT = 300

# quotePath: names with an accent come back as "na\303\257ve.txt", which no tool can open.
# fsmonitor: it starts a background process that keeps our pipes open, or runs a program the
# repository names, and reading the state of a folder must do neither.
_FLAGS = ("--no-pager", "-c", "core.quotePath=false", "-c", "core.fsmonitor=false")


def _run_git(args: list[str], cwd: Path, timeout: int = GIT_TIMEOUT) -> tuple[int, str, str]:
    """Run one git command in `cwd`. Never raises; returns (rc, stdout, stderr)."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true"}
    if args[0] != "commit":
        # Git answers in the computer's language; these answers are read by code. A commit keeps
        # the person's own settings, because their hooks run under them.
        env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            ["git", *_FLAGS, *args],
            cwd=str(cwd),
            capture_output=True,
            # Git writes UTF-8 everywhere; the default would be the Windows code page.
            encoding="utf-8",
            errors="replace",
            # Nothing here can answer a question, and the terminal belongs to the chat.
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            env=env,
            **NO_WINDOW,
        )
    except FileNotFoundError:
        return 127, "", "git is not installed"
    except subprocess.TimeoutExpired:
        return 124, "", f"git {args[0]} timed out after {timeout}s"
    except OSError as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _repo(ctx: ToolContext) -> tuple[str, str]:
    """(where the workspace is inside its repository, "" at the top or "sub/"), error)."""
    root = Path(ctx.root)
    rc, out, err = _run_git(["rev-parse", "--is-inside-work-tree", "--show-prefix"], root)
    if rc == 127:
        return "", "ERROR: git is not installed on this computer (or not on PATH)."
    lines = out.splitlines()
    if rc != 0 or not lines or lines[0] != "true":
        reason = (err or out).strip()
        if not reason or "not a git repository" in reason:
            return "", f"ERROR: {root} is not inside a git repository."
        # "Dubious ownership" and its kind come with the command that fixes them.
        return "", f"ERROR: git can't open the repository at {root}: {reason}"
    return (lines[1] if len(lines) > 1 else ""), ""


def _pathspecs(args: dict, ctx: ToolContext) -> tuple[list[str], str]:
    """The `paths` argument as pathspecs, or an error.

    Contained like every other path: with one path outside the repository `git diff` compares
    two plain files, so a read that never asks could show any file on the computer.
    """
    raw = args.get("paths") or args.get("path") or []
    if isinstance(raw, str):
        raw = [raw]
    root = Path(ctx.root).resolve()
    specs: list[str] = []
    for item in raw:
        try:
            rel = _resolve_contained(str(item), root).relative_to(root).as_posix()
        except (PathEscapeError, ValueError) as exc:
            return [], f"ERROR: {exc}"
        # "./" keeps a name that starts with ":" from being read as pathspec magic.
        specs.append("." if rel == "." else f"./{rel}")
    return specs, ""


def _unknown_paths(specs: list[str], root: Path) -> list[str]:
    """Those of `specs` that name nothing git knows and nothing on disk."""
    missing = []
    for spec in specs:
        if spec == "." or (root / spec).exists():
            continue
        rc, out, _ = _run_git(["ls-files", "--", spec], root)
        if rc == 0 and not out.strip():
            missing.append(spec.removeprefix("./"))
    return missing


def _entries(ctx: ToolContext, prefix: str) -> tuple[str, list[tuple[str, str]], int, str]:
    """(branch header, [(two-letter state, path)], changes outside the workspace, error)."""
    rc, out, err = _run_git(["status", "--porcelain=v1", "--branch", "-z"], Path(ctx.root))
    if rc != 0:
        return "", [], 0, f"ERROR: git status failed: {(err or out).strip()}"
    # -z: names exactly as they are, no quoting. A rename is followed by its old name.
    fields = iter(out.split("\0"))
    header = ""
    entries: list[tuple[str, str]] = []
    outside = 0
    for field in fields:
        if field.startswith("## "):
            header = field[3:]
            continue
        if len(field) < 4:
            continue
        state, path = field[:2], field[3:]
        old = next(fields, "") if state[0] in "RC" else ""
        if prefix and prefix.startswith(path):
            path = "./"  # the workspace itself is new to the repository
        elif not path.startswith(prefix):
            outside += 1
            continue
        else:
            path = path[len(prefix) :]
        entries.append((state, f"{old.removeprefix(prefix)} -> {path}" if old else path))
    return header, entries, outside, ""


def _branch(header: str, root: Path) -> str:
    if header.startswith("No commits yet on "):
        return f"{header.removeprefix('No commits yet on ')} (no commits yet)"
    if header.startswith("HEAD (no branch)"):
        _rc, sha, _ = _run_git(["rev-parse", "--short", "HEAD"], root)
        return f"none (HEAD is detached at {sha.strip()})"
    return header or "(unknown)"


def t_git_status(args: dict, ctx: ToolContext) -> str:
    """Branch, tracking, and what is staged / modified / untracked."""
    prefix, problem = _repo(ctx)
    if problem:
        return problem
    header, entries, outside, problem = _entries(ctx, prefix)
    if problem:
        return problem

    staged: list[str] = []
    unstaged: list[str] = []
    untracked: list[str] = []
    conflicts: list[str] = []
    for state, path in entries:
        if state == "??":
            untracked.append(path)
        elif "U" in state or state in ("AA", "DD"):
            conflicts.append(path)
        else:
            if state[0] != " ":
                staged.append(f"{state[0]}  {path}")
            if state[1] != " ":
                unstaged.append(f"{state[1]}  {path}")

    parts = [f"branch: {_branch(header, Path(ctx.root))}"]
    if prefix:
        parts.append(f"workspace: the {prefix} folder of a bigger repository")

    def section(title: str, rows: list[str]) -> None:
        if not rows:
            return
        parts.append(f"\n{title} ({len(rows)}):")
        parts.extend(f"  {r}" for r in rows[:100])
        if len(rows) > 100:
            parts.append(f"  … {len(rows) - 100} more")

    section("in conflict", conflicts)
    section("staged", staged)
    section("not staged", unstaged)
    section("untracked", untracked)
    if not entries:
        parts.append("\nworking tree clean")
    if outside:
        noun = "change is" if outside == 1 else "changes are"
        parts.append(f"\n({outside} more {noun} in this repository, outside the workspace)")
    return _truncate_ends("\n".join(parts))


def t_git_diff(args: dict, ctx: ToolContext) -> str:
    """The actual changes — unstaged by default, staged with staged=true."""
    root = Path(ctx.root)
    _prefix, problem = _repo(ctx)
    if problem:
        return problem
    specs, problem = _pathspecs(args, ctx)
    if problem:
        return problem

    staged = bool(args.get("staged", False))
    # --relative: paths from the workspace, and nothing outside it.
    # No colour: this is going to a model, and escape codes are noise it pays
    # for by the token.
    cmd = ["diff", "--relative", "--no-color", "--no-ext-diff"]
    if staged:
        cmd.append("--cached")
    if args.get("stat"):
        cmd.append("--stat")
    cmd += ["--", *(specs or ["."])]

    rc, out, err = _run_git(cmd, root)
    if rc != 0:
        return f"ERROR: git diff failed: {(err or out).strip()}"

    new_files: list[str] = []
    if not staged:
        rc, listing, _ = _run_git(
            ["ls-files", "--others", "--exclude-standard", "-z", "--", *(specs or ["."])], root
        )
        new_files = [f for f in listing.split("\0") if f] if rc == 0 else []
    note = ""
    if new_files:
        shown = ", ".join(new_files[:5]) + (", …" if len(new_files) > 5 else "")
        noun = "file is" if len(new_files) == 1 else "files are"
        note = f"({len(new_files)} new {noun} not in this diff because git doesn't track them yet: {shown})"

    if not out.strip():
        missing = _unknown_paths(specs, root)
        if missing:
            return (
                f"ERROR: no file here matches {', '.join(missing)}. git_status lists what changed."
            )
        where = "staged" if staged else "unstaged"
        return f"(no {where} changes)" + (f"\n{note}" if note else "")
    if len(out) > MAX_DIFF_CHARS:
        note = (
            f"(This diff is {len(out):,} characters, too long to show whole. Use stat=true for "
            "the list of files, then paths=[...] for a few at a time.)"
            + (f"\n{note}" if note else "")
        )
    return _truncate_ends(out.rstrip("\n"), MAX_DIFF_CHARS) + (f"\n\n{note}" if note else "")


def t_git_log(args: dict, ctx: ToolContext) -> str:
    """Recent commits, oneline, for orientation and message style."""
    root = Path(ctx.root)
    _prefix, problem = _repo(ctx)
    if problem:
        return problem
    specs, problem = _pathspecs(args, ctx)
    if problem:
        return problem

    try:
        count = max(1, min(int(args.get("count", 15)), 200))
    except (TypeError, ValueError):
        count = 15

    if _run_git(["rev-parse", "--verify", "--quiet", "HEAD"], root)[0] != 0:
        return "(no commits yet)"
    cmd = ["log", f"-{count}", "--no-color", "--date=short", "--pretty=%h  %ad  %an  %s"]
    rc, out, err = _run_git([*cmd, *(["--", *specs] if specs else [])], root)
    if rc != 0:
        return f"ERROR: git log failed: {(err or out).strip()}"
    if not out.strip():
        return f"(no commits touch {', '.join(s.removeprefix('./') for s in specs)})"
    return _truncate_ends(out.strip())


def _file_list(names: list[str], limit: int = 10) -> str:
    more = len(names) - limit
    return ", ".join(names[:limit]) + (f" and {more} more" if more > 0 else "")


def t_git_commit(args: dict, ctx: ToolContext) -> str:
    """Commit staged changes, or `paths`, or everything already tracked."""
    root = Path(ctx.root)
    prefix, problem = _repo(ctx)
    if problem:
        return problem

    message = str(args.get("message") or "").strip()
    if not message:
        return "ERROR: missing argument 'message'"
    specs, problem = _pathspecs(args, ctx)
    if problem:
        return problem

    if specs:
        rc, out, err = _run_git(["add", "--", *specs], root)
        if rc != 0:
            return f"ERROR: git add failed: {(err or out).strip()}".replace("'./", "'")
    if args.get("all"):
        # -u, not -A: stage changes to files git already tracks. Sweeping up
        # every untracked file is how build output and stray scratch files end
        # up in history, and the model cannot see what is in .gitignore's blind
        # spots as well as the user can.
        rc, out, err = _run_git(["add", "-u", "--", "."], root)
        if rc != 0:
            return f"ERROR: git add -u failed: {(err or out).strip()}"

    rc, staged_out, _ = _run_git(["diff", "--cached", "--name-only", "-z"], root)
    files = [posixpath.relpath(name, prefix or ".") for name in staged_out.split("\0") if name]
    if rc == 0 and not files:
        return (
            "ERROR: nothing staged to commit. Stage specific files with "
            "paths=[...] (new files need this), or pass all=true to include every "
            "tracked change."
        )

    rc, out, err = _run_git(["commit", "-m", message], root, timeout=COMMIT_TIMEOUT)
    if rc != 0:
        detail = "\n".join(part.strip() for part in (err, out) if part.strip())
        return f"ERROR: git commit failed: {detail}"

    _rc, sha, _ = _run_git(["rev-parse", "--short", "HEAD"], root)
    noun = "file" if len(files) == 1 else "files"
    done = (
        f"OK: committed {sha.strip() or 'HEAD'}  ({len(files)} {noun}: {_file_list(files)})\n"
        f"{message.splitlines()[0]}"
    )
    if _run_git(["symbolic-ref", "--quiet", "HEAD"], root)[0] != 0:
        done += (
            "\nNote: HEAD is detached, so this commit is on no branch and git will drop it in "
            "time. Tell the user; `git switch -c <name>` keeps it."
        )
    return done


def commit_preview(args: dict, root: Path) -> str:
    """The files a git_commit would record, for the approval prompt. "" when it can't tell."""
    ctx = ToolContext(root=root)
    prefix, problem = _repo(ctx)
    if problem:
        return ""
    specs, problem = _pathspecs(args, ctx)
    if problem:
        return ""
    _header, entries, _outside, problem = _entries(ctx, prefix)
    if problem:
        return ""
    chosen = {path: state[0] for state, path in entries if state[0] not in " ?"}
    if args.get("all"):
        chosen.update({path: state[1] for state, path in entries if state[1] not in " ?"})
    if specs:
        rc, out, _ = _run_git(["add", "--dry-run", "--", *specs], root)
        for line in out.splitlines() if rc == 0 else []:
            verb, _, name = line.partition(" ")
            path = name.strip("'")
            if path.startswith(prefix):
                chosen.setdefault(path[len(prefix) :], "D" if verb == "remove" else "M")
        known = dict((path, state) for state, path in entries)
        for path in chosen:
            if known.get(path) == "??":
                chosen[path] = "A"
    if not chosen:
        return ""
    rows = [f"  {state}  {path}" for path, state in sorted(chosen.items())]
    more = len(rows) - 20
    noun = "file" if len(rows) == 1 else "files"
    return (
        f"  {len(rows)} {noun}\n"
        + "\n".join(rows[:20])
        + (f"\n  … {more} more" if more > 0 else "")
    )


GIT_TOOLS = {
    "git_status": t_git_status,
    "git_diff": t_git_diff,
    "git_log": t_git_log,
    "git_commit": t_git_commit,
}


GIT_TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": (
                "Branch and what has changed: staged, not staged, and untracked. "
                "Start here before reviewing or committing."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": (
                "The actual line-by-line changes in the work tree. Unstaged by "
                "default; pass staged=true for what is about to be committed, "
                "stat=true for a summary instead of full text. Read this before "
                "writing a commit message — describe what the diff does, not what "
                "you intended."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "staged": {"type": "boolean"},
                    "stat": {"type": "boolean"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_log",
            "description": (
                "Recent commits, one per line. Useful for orientation and for "
                "matching the project's existing commit-message style."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_commit",
            "description": (
                "Commit with `message`. Commits what is already staged; pass "
                "paths=[...] to stage those first, or all=true for every tracked "
                "change. Never stages untracked files. Read git_diff first and "
                "write the message from what actually changed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "all": {"type": "boolean"},
                },
                "required": ["message"],
            },
        },
    },
]
