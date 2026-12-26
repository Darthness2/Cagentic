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

import posixpath
import re
import subprocess
from pathlib import Path

from . import processes
from .fmt import fmt_ago
from .tools import (
    PathEscapeError,
    ToolContext,
    _resolve_contained,
    _truncate_ends,
    stop_requested,
)

# Long enough for a real review diff, short enough not to swallow the context
# window when the model asks for the whole working tree at once.
MAX_DIFF_CHARS = 20000
GIT_TIMEOUT = 30
# A commit runs the repository's own hooks, and a hook that lints or tests takes minutes.
COMMIT_TIMEOUT = 300

# quotePath: names with an accent come back as "na\303\257ve.txt", which no tool can open.
# fsmonitor: it starts a background process that keeps our pipes open, or runs a program the
# repository names, and reading the state of a folder must do neither.
# showSignature: a signature is checked by the program the repository names.
_FLAGS = (
    *("--no-pager", "-c", "core.quotePath=false", "-c", "core.fsmonitor=false"),
    *("-c", "log.showSignature=false"),
)


# Git's own file for work that was stopped halfway, in the order git itself looks.
_HALF_DONE = (
    ("rebase-merge", "git rebase"),
    ("rebase-apply/applying", "git am"),
    ("rebase-apply", "git rebase"),
    ("MERGE_HEAD", "git merge"),
    ("CHERRY_PICK_HEAD", "git cherry-pick"),
    ("REVERT_HEAD", "git revert"),
)
_GOES_ON = ("git rebase", "git am")  # with --continue; a commit finishes the others
# What a merge writes around the two versions of a line. Not the ======= between them, which is
# also how a heading is underlined.
_MARKS = re.compile(rb"^(?:<{7}|>{7})(?: |\r?$)", re.MULTILINE)


def _run_git(args: list[str], cwd: Path) -> tuple[int, str, str]:
    """Ask git something in `cwd`. Never raises; returns (rc, stdout, stderr)."""
    program = processes.program("git")
    if program is None:
        return 127, "", "git is not installed"
    try:
        proc = subprocess.run(
            [program, *_FLAGS, *args],
            cwd=str(cwd),
            capture_output=True,
            # Git writes UTF-8 everywhere; the default would be the Windows code page.
            encoding="utf-8",
            errors="replace",
            # Nothing here can answer a question, and the terminal belongs to the chat: in a
            # session of its own, an ssh that wants a passphrase can't ask there either.
            stdin=subprocess.DEVNULL,
            timeout=GIT_TIMEOUT,
            # Git answers in the computer's language; these answers are read by code.
            env={**processes.child_environment(), "LC_ALL": "C"},
            **processes.own_group(),
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"git {args[0]} timed out after {GIT_TIMEOUT}s"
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


def _is_there(path: str, root: Path) -> bool:
    try:
        return _resolve_contained(path, root).exists()
    except (PathEscapeError, ValueError, OSError):  # outside, or longer than any name can be
        return False


def _pathspecs(args: dict, ctx: ToolContext) -> tuple[list[str], str]:
    """The `paths` argument as pathspecs, or an error.

    Contained like every other path: with one path outside the repository `git diff` compares
    two plain files, so a read that never asks could show any file on the computer.
    """
    raw = args.get("paths") or args.get("path") or []
    if isinstance(raw, str):
        raw = [raw]
    root = Path(ctx.root).resolve()
    if len(raw) == 1 and not _is_there(str(raw[0]), root):
        # "a.py, b.py" in one piece, which is how small models write a list.
        parts = [part.strip() for part in str(raw[0]).split(",")]
        raw = parts if all(part and _is_there(part, root) for part in parts) else raw
    specs: list[str] = []
    for item in raw:
        try:
            rel = _resolve_contained(str(item), root).relative_to(root).as_posix()
        except (PathEscapeError, ValueError) as exc:
            return [], f"ERROR: {exc}"
        if any(len(name) > 255 for name in rel.split("/")):
            # No system has such a name. Git on Windows dies of it and leaves its lock behind.
            return [], f"ERROR: this is no path: {rel[:60]}…"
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


def _from_here(path: str, prefix: str) -> str:
    """A path from the top of the repository as one from the workspace: ../x is outside it."""
    if prefix.startswith(path):
        return "./"  # the workspace itself is new to the repository
    return posixpath.relpath(f"/{path}", f"/{prefix}") + ("/" if path.endswith("/") else "")


def _entries(ctx: ToolContext, prefix: str) -> tuple[str, list[tuple[str, str]], str]:
    """(branch header, [(two-letter state, path)], error)."""
    rc, out, err = _run_git(["status", "--porcelain=v1", "--branch", "-z"], Path(ctx.root))
    if rc != 0:
        return "", [], f"ERROR: git status failed: {(err or out).strip()}"
    # -z: names exactly as they are, no quoting. A rename is followed by its old name.
    fields = iter(out.split("\0"))
    header = ""
    entries: list[tuple[str, str]] = []
    for field in fields:
        if field.startswith("## "):
            header = field[3:]
        elif len(field) >= 4:
            state, path = field[:2], _from_here(field[3:], prefix)
            old = _from_here(next(fields, ""), prefix) if state[0] in "RC" else ""
            entries.append((state, f"{old} -> {path}" if old else path))
    return header, entries, ""


def _in_conflict(state: str) -> bool:
    return "U" in state or state in ("AA", "DD")


def _half_done(root: Path) -> str:
    """What was stopped in the middle: "git merge", another of `_HALF_DONE`, or ""."""
    asked = [arg for name, _ in _HALF_DONE for arg in ("--git-path", name)]
    rc, out, _ = _run_git(["rev-parse", *asked], root)
    places = out.splitlines() if rc == 0 else []
    return next(
        (kind for place, (_, kind) in zip(places, _HALF_DONE) if (root / place).exists()), ""
    )


def _branch(header: str, root: Path) -> str:
    if header.startswith("No commits yet on "):
        return f"{header.removeprefix('No commits yet on ')} (no commits yet)"
    if header.startswith("HEAD (no branch)"):
        _rc, sha, _ = _run_git(["rev-parse", "--short", "HEAD"], root)
        return f"none (HEAD is detached at {sha.strip()})"
    return header or "(unknown)"


def t_git_status(args: dict, ctx: ToolContext) -> str:
    """Branch, tracking, and what is staged / modified / untracked."""
    root = Path(ctx.root)
    prefix, problem = _repo(ctx)
    if problem:
        return problem
    header, everything, problem = _entries(ctx, prefix)
    if problem:
        return problem
    entries = [(state, path) for state, path in everything if not path.startswith("../")]

    staged: list[str] = []
    unstaged: list[str] = []
    untracked: list[str] = []
    conflicts: list[str] = []
    for state, path in entries:
        if state == "??":
            untracked.append(path)
        elif _in_conflict(state):
            conflicts.append(path)
        else:
            if state[0] != " ":
                staged.append(f"{state[0]}  {path}")
            if state[1] != " ":
                # Git only keeps files, so a folder here is a submodule. Without a word about it
                # "commit everything" found nothing to commit, again and again.
                inner = "  (a repository of its own: commit inside it)"
                unstaged.append(f"{state[1]}  {path}{inner if (root / path).is_dir() else ''}")

    parts = [f"branch: {_branch(header, root)}"]
    if prefix:
        parts.append(f"workspace: the {prefix} folder of a bigger repository")
    if halfway := _half_done(root):
        next_ = f"`{halfway} --continue` goes on"
        if halfway not in _GOES_ON:
            next_ = "git_commit finishes it"
        first = "once no file is in conflict, " if conflicts else ""
        parts.append(f"halfway through a {halfway}: {first}{next_}, `{halfway} --abort` undoes it")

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
    if outside := len(everything) - len(entries):
        noun = "change is" if outside == 1 else "changes are"
        parts.append(f"\n({outside} more {noun} in this repository, outside the workspace)")
    return _truncate_ends("\n".join(parts))


# --relative: paths from the workspace, and nothing outside it. No colour: escape codes are noise a
# model pays for by the token. No programs either: a folder that came as a zip has settings of its
# own for git, and those can name one to run for every file that is compared. Nobody is asked here.
_AS_IT_IS = ("--relative", "--no-color", "--no-ext-diff", "--no-textconv")


def _whole_or_cut(diff: str, note: str = "") -> str:
    """A diff, with what to do about one that is too long to show."""
    if len(diff) > MAX_DIFF_CHARS:
        note = (
            f"(This diff is {len(diff):,} characters, too long to show whole. Use stat=true for "
            "the list of files, then paths=[...] for a few at a time.)"
            + (f"\n{note}" if note else "")
        )
    return _truncate_ends(diff.rstrip("\n"), MAX_DIFF_CHARS) + (f"\n\n{note}" if note else "")


def _of_commit(named: str, specs: list[str], stat: bool, root: Path) -> str:
    """What one commit changed, below what was written about it.

    "What did I do in the last commit?" was answered from the files as they are now: nothing.
    """
    rc, found = 1, ""
    if not named.startswith("-"):  # an option of git's, and "--output=x" writes a file
        rc, found, _ = _run_git(["rev-parse", "--verify", "--quiet", f"{named}^{{commit}}"], root)
    if rc != 0:
        return (
            f"ERROR: there is no commit {named} here. git_log lists them. HEAD is the newest, "
            "HEAD~1 the one before it."
        )
    cmd = ["show", *_AS_IT_IS, "--date=short"]
    # A merge changed what it brought in, which is how it differs from the side it was made on.
    cmd += [
        "-m",
        "--first-parent",
        "--format=%h  %ad  %an%n%n%B%x00",
        *(["--stat"] if stat else []),
    ]
    rc, out, err = _run_git([*cmd, found.strip(), "--", *(specs or ["."])], root)
    if rc != 0:
        return f"ERROR: git show failed: {(err or out).strip()}"
    about, _, changes = out.partition("\0")
    if not changes.strip():
        where = ", ".join(s.removeprefix("./") for s in specs if s != ".") or "this folder"
        return f"(commit {named} changed nothing in {where})"
    return f"{about.strip()}\n\n" + _whole_or_cut(changes.lstrip("\n"))


def t_git_diff(args: dict, ctx: ToolContext) -> str:
    """The actual changes — unstaged by default, staged with staged=true, or one commit's."""
    root = Path(ctx.root)
    _prefix, problem = _repo(ctx)
    if problem:
        return problem
    specs, problem = _pathspecs(args, ctx)
    if problem:
        return problem
    if commit := str(args.get("commit") or "").strip():
        return _of_commit(commit, specs, bool(args.get("stat")), root)

    staged = bool(args.get("staged", False))
    cmd = ["diff", *_AS_IT_IS]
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
    return _whole_or_cut(out, note)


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


_NOTHING_STAGED = (
    "ERROR: nothing staged to commit. Stage specific files with paths=[...] (new files need "
    "this), or pass all=true to include every tracked change."
)


def _file_list(names: list[str], limit: int = 10) -> str:
    more = len(names) - limit
    return ", ".join(names[:limit]) + (f" and {more} more" if more > 0 else "")


def _has_marks(path: Path) -> bool:
    try:
        return bool(_MARKS.search(path.read_bytes()))
    except OSError:
        return False  # deleted on one side


def _to_commit(args: dict, ctx: ToolContext) -> tuple[dict[str, str], str]:
    """({path: "", "new" or "deleted"} of what a git_commit would record, why it can't be made)."""
    root = Path(ctx.root)
    prefix, problem = _repo(ctx)
    if problem:
        return {}, problem
    specs, problem = _pathspecs(args, ctx)
    if problem:
        return {}, problem
    _header, entries, problem = _entries(ctx, prefix)
    if problem:
        return {}, problem

    everything = bool(args.get("all"))
    here = [(state, path) for state, path in entries if not path.startswith("../")]
    tracked = {path for state, path in here if state != "??"}
    new = [path for state, path in here if state == "??"]
    chosen: dict[str, str] = {}
    for state, path in entries:
        # `all` is every change below the workspace; what is staged goes along from anywhere.
        last = state[1] if everything and path in tracked and state[1] != " " else state[0]
        if last not in " ?":
            chosen[path] = "deleted" if last == "D" else "new" if state[0] == "A" else ""
    added: set[str] = set()
    if specs:
        rc, out, err = _run_git(["add", "--dry-run", "--", *specs], root)
        if rc != 0:
            return {}, _refused("add", (err or out).strip(), root)
        for line in out.splitlines():
            verb, _, name = line.partition(" ")
            path = _from_here(name[1:-1], prefix)
            added.add(path)
            if verb == "remove":
                chosen[path] = "deleted"
            chosen.setdefault(path, "" if path in tracked else "new")

    conflicts = [path for state, path in here if _in_conflict(state)]
    if marked := [path for path in conflicts if _has_marks(root / path)]:
        # Git takes a file that is added for solved, so both versions and the marks between them
        # went into the commit, and the merge was over.
        return {}, (
            "ERROR: the marks of a conflict (<<<<<<< and >>>>>>>) are still in "
            f"{_file_list(marked)}. Nothing was committed. Decide what stays, take the marks out, "
            "then commit."
        )
    if unsolved := [path for path in conflicts if not everything and path not in added]:
        return {}, (
            f"ERROR: still in conflict: {_file_list(unsolved)}. Nothing was committed. When what "
            "is inside is right, name them in paths=[...] and commit again."
        )
    if chosen or _half_done(root) == "git merge":  # can come to nothing new, and still counts
        return chosen, ""
    if everything and new:
        return {}, (
            "ERROR: nothing to commit but new files, and those are only taken when they are named "
            f"in paths=[...]: {_file_list(new)}"
        )
    if specs:
        names = _file_list([spec.removeprefix("./") for spec in specs])
        return {}, f"ERROR: nothing to commit, no change since the last commit in: {names}"
    return {}, _NOTHING_STAGED if here else "ERROR: nothing to commit, no file has changed."


def commit_problem(args: dict, ctx: ToolContext) -> str:
    """What a git_commit would come back with whatever the person answers, or ""."""
    if not str(args.get("message") or "").strip():
        return "ERROR: missing argument 'message'"
    return _to_commit(args, ctx)[1]


def commit_preview(args: dict, root: Path) -> str:
    """The files a git_commit would record, for the person who is asked. "" when it can't tell."""
    chosen, _problem = _to_commit(args, ToolContext(root=root))
    rows = [f"  {path}{f' ({what})' if what else ''}" for path, what in sorted(chosen.items())]
    if not rows:
        return ""
    more = [f"  … {len(rows) - 20} more"] if len(rows) > 20 else []
    return "\n".join([f"{len(rows)} file{'' if len(rows) == 1 else 's'}:", *rows[:20], *more])


def _refused(what: str, said: str, root: Path, rc: int = 0) -> str:
    """The answer when git said no, with a way on for what everybody runs into."""
    lock = root / _run_git(["rev-parse", "--git-path", "index.lock"], root)[1].strip()
    if lock.is_file():
        return (
            "ERROR: another git is busy in this repository, or one was stopped halfway and left its "
            f"lock behind ({fmt_ago(lock.stat().st_mtime)}). Nothing was committed. If no other git "
            f"is running, delete {lock} and try again."
        )
    if what == "commit":
        if _run_git(["var", "GIT_COMMITTER_IDENT"], root)[0] != 0:
            return (
                "ERROR: git doesn't know whose name goes on a commit, so nothing was committed. Ask "
                "the user which name and email address to use, then run `git config --global "
                "user.name NAME` and `git config --global user.email ADDRESS`, and commit again."
            )
        if rc == 1:
            # Git's own failures end with 128. What is printed is the hook's, and with nothing
            # around it nobody knew who was talking, or that there was no commit.
            return (
                "ERROR: a check before the commit (a git hook) said no, so nothing was committed."
                f"\n{said or '(it gave no reason)'}"
            )
    return f"ERROR: git {what} failed: {said}".replace("'./", "'")


def _commit(message: str, ctx: ToolContext) -> str:
    """Run `git commit`. "" once it is made, or why it wasn't."""
    root = Path(ctx.root)
    head = ["rev-parse", "--verify", "--quiet", "HEAD"]
    before = _run_git(head, root)
    rc, ended = 0, ""
    try:
        # Its hooks can take minutes, start programs and ask questions at the terminal, so it runs
        # like any command: with an empty input, and Stop ends all of it.
        proc = processes.Command(
            [processes.program("git") or "git", *_FLAGS, "commit", "-m", message], cwd=root
        ).wait(COMMIT_TIMEOUT, stop_requested(ctx))
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except processes.Stopped as exc:
        ended, out, err = "stopped by the user", exc.stdout, exc.stderr
    except subprocess.TimeoutExpired as exc:
        ended, out, err = processes.timed_out(COMMIT_TIMEOUT), str(exc.output), str(exc.stderr)
    except OSError as exc:
        rc, out, err = -1, "", str(exc)
    if rc == 0 and not ended or _run_git(head, root) != before:
        return ""  # also when only the hook that runs after a commit was ended
    said = _truncate_ends("\n".join(part.strip() for part in (err, out) if part.strip()))
    if ended:
        return f"ERROR: {ended}, so nothing was committed." + (f"\n{said}" if said else "")
    return _refused("commit", said, root, rc)


def t_git_commit(args: dict, ctx: ToolContext) -> str:
    """Commit staged changes, or `paths`, or everything already tracked."""
    root = Path(ctx.root)
    if problem := commit_problem(args, ctx):
        return problem
    message = str(args["message"]).strip()

    # -u, not -A: stage changes to files git already tracks. Sweeping up every untracked file is
    # how build output and stray scratch files end up in history, and the model cannot see what is
    # in .gitignore's blind spots as well as the user can.
    specs, _ = _pathspecs(args, ctx)
    for asked, which in ((specs, ["--", *specs]), (args.get("all"), ["-u", "--", "."])):
        rc, out, err = _run_git(["add", *which], root) if asked else (0, "", "")
        if rc != 0:
            return _refused("add", (err or out).strip(), root)

    prefix, _ = _repo(ctx)
    rc, staged_out, _ = _run_git(["diff", "--cached", "--name-only", "-z"], root)
    files = [_from_here(name, prefix) for name in staged_out.split("\0") if name]
    halfway = _half_done(root)
    if rc == 0 and not files and halfway != "git merge":
        return _NOTHING_STAGED  # all that changed is inside a submodule

    if problem := _commit(message, ctx):
        return problem

    _rc, sha, _ = _run_git(["rev-parse", "--short", "HEAD"], root)
    noun = "file" if len(files) == 1 else "files"
    what = f"  ({len(files)} {noun}: {_file_list(files)})" if files else ""
    done = f"OK: committed {sha.strip() or 'HEAD'}{what}\n{message.splitlines()[0]}"
    if halfway in _GOES_ON:
        return f"{done}\nNote: the {halfway} is still halfway. `{halfway} --continue` goes on."
    if _run_git(["symbolic-ref", "--quiet", "HEAD"], root)[0] != 0:
        done += (
            "\nNote: HEAD is detached, so this commit is on no branch and git will drop it in "
            "time. Tell the user; `git switch -c <name>` keeps it."
        )
    return done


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
                "The changes, line by line: what is not staged yet, staged=true for what a "
                "commit would take, or commit=HEAD for what the newest commit did (HEAD~1 the "
                "one before). stat=true shows only how much per file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "staged": {"type": "boolean"},
                    "commit": {"type": "string"},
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
                "Commit with `message` what is staged. paths=[...] stages those files "
                "first, all=true every tracked change, never new files. Never pushes."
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
