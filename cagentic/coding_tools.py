"""Coding-agent tools absorbed from Collama.

Collama (the standalone terminal coding agent) was folded into Cagentic;
this module carries the tools that only existed there: parser-only syntax
checking, batch multi-edit, Jupyter notebook editing, the worktree stack,
PowerShell, sub-agent forking, the persistent-task-graph writers, briefs,
and the multi-agent team/coordinator surface.

Follows the same pattern as `cagentic.github`: a TOOLS dict plus a
TOOL_SCHEMAS list that `cagentic.tools` merges into its registry.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import textwrap
import uuid
from typing import Any, Callable

from .tasks import OPEN, status_of
from .tools import (
    _EDIT_NOT_FOUND,
    PathEscapeError,
    ToolContext,
    ToolError,
    _as_tag_list,
    _find_file,
    _loose_note,
    _not_saved,
    _note_file_version,
    _plan_edit,
    _read_text_robust,
    _record_edit,
    _resolve_contained,
    _restore_eol,
    _stale_file_error,
    _task_items,
    _truncate,
    _which,
    _write_text_raw,
    apply_change,
    folder_to_open,
    job_meant,
    job_told,
)

# ============================================================================
# check_syntax — parser-only syntax linting across many languages
# ============================================================================

_SYNTAX_EXT_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".sh": "bash",
    ".bash": "bash",
    ".go": "go",
    ".rs": "rust",
    ".toml": "toml",
    ".html": "html",
    ".xml": "xml",
    ".css": "css",
}


def _check_python(src: str, label: str) -> tuple[bool, str]:
    try:
        compile(src, label, "exec")
    except SyntaxError as e:
        loc = f"{e.filename or label}:{e.lineno or '?'}:{e.offset or '?'}"
        return False, f"SyntaxError at {loc}: {e.msg}"
    return True, "ok"


def _check_json(src: str, label: str) -> tuple[bool, str]:
    import json as _json

    try:
        _json.loads(src)
    except _json.JSONDecodeError as e:
        return False, f"JSONDecodeError at {label}:{e.lineno}:{e.colno}: {e.msg}"
    return True, "ok"


def _check_yaml(src: str, label: str) -> tuple[bool, str]:
    try:
        import yaml
    except ImportError:
        return True, "skipped (PyYAML not installed)"
    try:
        list(yaml.safe_load_all(src))
    except yaml.YAMLError as e:
        return False, f"YAMLError in {label}: {e}"
    return True, "ok"


def _check_toml(src: str, label: str) -> tuple[bool, str]:
    try:
        import tomllib  # py311+
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            return True, "skipped (no tomllib/tomli)"
    try:
        tomllib.loads(src)
    except Exception as e:
        return False, f"TOMLDecodeError in {label}: {e}"
    return True, "ok"


_CHECK_SECONDS = 15  # reading a file takes them a second or two


def _asked(program: str | None, args: list[str], src: str, name: str = "") -> tuple[int, str]:
    """What a language's own tool makes of the source: its exit code, and what it said. -1 when it
    isn't installed or gives no answer, with the reason.

    Through `processes`, so without a black window that comes up behind the app at every check. With
    *name*, it reads a file of that name in a folder without anything else, so no project's
    settings either.
    """
    from . import processes
    from .mcp_transports import through_cmd

    if program is None:
        return -1, "not installed"
    command: str | list[str] = [program, *args]
    if program.lower().endswith(".cmd"):  # npm's, on Windows
        command = through_cmd(program, args, os.environ.get("COMSPEC", "cmd.exe"))
    with tempfile.TemporaryDirectory(
        prefix="cagentic-check-", ignore_cleanup_errors=True
    ) as folder:
        if name:
            with open(os.path.join(folder, name), "w", encoding="utf-8", newline="") as f:
                f.write(src)
        try:
            done = processes.Command(command, cwd=folder, input=None if name else src)
            result = done.wait(_CHECK_SECONDS)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return -1, "didn't answer"
    return result.returncode, (result.stderr or result.stdout).strip()


def _check_js(src: str, label: str) -> tuple[bool, str]:
    """As a script and as a module, because node takes what it is given for a script: it called
    every file with an `import` in it broken."""
    from . import processes

    node, said = processes.program("node"), ""
    for kind in ("commonjs", "module"):
        code, words = _asked(node, [f"--input-type={kind}", "--check", "-"], src)
        if code == 0:
            return True, "ok"
        if code == -1:
            return True, f"skipped (node {words})"
        if not said or re.search(r"\bmodules?$|'export'$", said):
            # What follows the sentence is about node's own files.
            sentence = re.search(r"Error: .*", words)
            said = words[: sentence.end() if sentence else None].replace("[stdin]", label)
    if said.endswith("Unexpected token '<'") and not src.lstrip().startswith("<"):
        return _check_with_tsc(src, label, ".jsx")
    return False, said


def _check_with_tsc(src: str, label: str, kind: str) -> tuple[bool, str]:
    """TypeScript, and JSX, which node can't read. Only how it is written: whether the types fit and
    the imports exist can't be told without the project, and said that every file with an import in
    it was broken."""
    from . import processes

    name = "source" + kind
    settings = "--noEmit --noResolve --skipLibCheck --allowJs --jsx preserve"
    args = [*settings.split(), "--target", "esnext", "--module", "esnext", name]
    tsc = processes.program("tsc.cmd" if os.name == "nt" else "tsc")
    code, words = _asked(tsc, args, src, name)
    if code > 0 and "error TS" not in words:  # it is there, but the node it runs on isn't
        code, words = -1, "didn't answer"
    if code == -1:
        return True, f"skipped (TypeScript's tsc {words})"
    wrong = re.findall(r"^\S*\((\d+),\d+\): error (TS(?:1|17)\d{3}: .*)", words, re.MULTILINE)
    if wrong:
        return False, "\n".join(f"{label}:{line}: {what}" for line, what in wrong[:20])
    return True, "ok (how it is written; not its types or imports)"


def _check_bash(src: str, label: str) -> tuple[bool, str]:
    from . import processes

    shell = processes.program("bash")
    if os.name == "nt":
        # The first `bash` on the PATH is usually WSL's, which reports "no installed
        # distributions" as if it were a syntax error. run_bash knows a better one.
        from .tools import windows_posix_shell

        shell = windows_posix_shell()
    code, words = _asked(shell, ["-n"], src)
    if code in (0, -1):
        return True, "ok" if code == 0 else f"skipped (bash {words})"
    return False, re.sub(r"^.*?: (?=line \d)", f"{label}: ", words, flags=re.MULTILINE)


def _check_go(src: str, label: str) -> tuple[bool, str]:
    from . import processes

    code, words = _asked(processes.program("gofmt"), ["-e"], src)
    if code in (0, -1):
        return True, "ok" if code == 0 else f"skipped (gofmt {words})"
    return False, words.replace("<standard input>", label)


def _check_rust(src: str, label: str) -> tuple[bool, str]:
    """With rustfmt, which only reads. rustc also looks for what the file uses, and there is
    nothing of the project around it."""
    from . import processes

    args = ["--edition", "2021", "--emit", "stdout"]
    code, words = _asked(processes.program("rustfmt"), args, src)
    if code == 0:
        return True, "ok"
    if code == -1 or "--> <stdin>" not in words or words.startswith("error[internal]"):
        return True, f"skipped (rustfmt {words.splitlines()[0] if words else 'said nothing'})"
    return False, words.replace("<stdin>", label)


def _check_xml_like(src: str, label: str) -> tuple[bool, str]:
    # HTML uses the lenient stdlib parser (catches gross issues); XML is strict.
    if label.lower().endswith((".html", ".htm")):
        from html.parser import HTMLParser

        class _P(HTMLParser):
            def error(self, msg):
                raise ValueError(msg)

        p = _P()
        try:
            p.feed(src)
            p.close()
        except Exception as e:
            return False, f"HTMLParseError in {label}: {e}"
        return True, "ok"
    import xml.etree.ElementTree as ET

    try:
        ET.fromstring(src)
    except ET.ParseError as e:
        return False, f"XMLParseError in {label}: {e}"
    return True, "ok"


def _check_css(src: str, label: str) -> tuple[bool, str]:
    # Stdlib has no CSS parser; brace-balance catches the common
    # "model cut the file off mid-rule" case.
    depth, line = 0, 1
    # Not the ones in a comment or in quotation marks.
    apart = r"""/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'"""
    for ch in re.sub(apart, lambda m: "\n" * m[0].count("\n"), src, flags=re.DOTALL):
        if ch == "{":
            depth += 1
        elif ch == "\n":
            line += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, f"CSS in {label}: stray '}}' in line {line}"
    if depth != 0:
        return False, f"CSS in {label}: {depth} unclosed brace(s)"
    return True, "ok (brace-balance only; install a CSS linter for full check)"


_SYNTAX_CHECKERS = {
    "python": lambda s, l: _check_python(s, l),
    "json": lambda s, l: _check_json(s, l),
    "yaml": lambda s, l: _check_yaml(s, l),
    "javascript": lambda s, l: _check_js(s, l),
    # As .tsx only what is called that: `<T>value` means a type in the one and a tag in the other.
    "typescript": lambda s, l: _check_with_tsc(s, l, ".tsx" if l.endswith("x") else ".ts"),
    "jsx": lambda s, l: _check_with_tsc(s, l, ".jsx"),
    "bash": lambda s, l: _check_bash(s, l),
    "go": lambda s, l: _check_go(s, l),
    "rust": lambda s, l: _check_rust(s, l),
    "toml": lambda s, l: _check_toml(s, l),
    "html": lambda s, l: _check_xml_like(s, l),
    "xml": lambda s, l: _check_xml_like(s, l),
    "css": lambda s, l: _check_css(s, l),
}


def _verdict(ok: bool, msg: str) -> str:
    """Not a PASS where nobody looked: the app has no PyYAML, and most computers no tsc."""
    return "FAIL" if not ok else "SKIP" if msg.startswith("skipped (") else "PASS"


def t_check_syntax(args: dict, ctx: ToolContext) -> str:
    """Parser-only syntax check across one or more files / inline snippets.
    Read-only — never executes the code under test."""
    paths = args.get("paths") or ([args["path"]] if args.get("path") else [])
    content = args.get("content")
    language = (args.get("language") or "").lower().strip() or None

    if content is not None and not paths:
        if not language:
            return "ERROR: 'language' is required when checking inline 'content'."
        checker = _SYNTAX_CHECKERS.get(language)
        if not checker:
            return f"ERROR: unsupported language '{language}'. Known: {', '.join(sorted(_SYNTAX_CHECKERS))}"
        ok, msg = checker(content, f"<inline:{language}>")
        return f"{_verdict(ok, msg)}  <inline:{language}>  {msg}"

    if not paths:
        return "ERROR: provide 'paths' (list of files) or 'content' + 'language'."

    lines: list[str] = []
    any_fail = False
    for raw in paths:
        try:
            p = _find_file(raw, ctx.root)
            src = _read_text_robust(p)
        except (PathEscapeError, ToolError, OSError, ValueError) as e:
            lines.append(f"FAIL  {raw}  {e}")
            any_fail = True
            continue
        lang = language or _SYNTAX_EXT_LANG.get(p.suffix.lower())
        if not lang:
            lines.append(f"SKIP  {raw}  unknown extension '{p.suffix}'")
            continue
        checker = _SYNTAX_CHECKERS.get(lang)
        if not checker:
            lines.append(f"SKIP  {raw}  no checker for '{lang}'")
            continue
        ok, msg = checker(src, str(p))
        any_fail = any_fail or not ok
        lines.append(f"{_verdict(ok, msg)}  {raw}  [{lang}]  {msg}")

    found = "FAILED" if any_fail else "all passed"
    if not any_fail and (skipped := sum(line.startswith("SKIP") for line in lines)):
        found = "nothing was checked"
        if len(lines) > skipped:
            found = f"{len(lines) - skipped} passed, {skipped} not checked"
    return _truncate(f"syntax check: {found}\n" + "\n".join(lines))


# ============================================================================
# multi_edit — atomic batch of edits against one file
# ============================================================================


def plan_multi_edit(raw: str, edits: list) -> tuple[str | None, str, list[str]]:
    """Pure core of t_multi_edit — returns (new_text, error, per-edit notes).

    Each edit is matched the way edit_file matches it, against the result of the one before.
    """
    if not isinstance(edits, list) or not edits:
        return (
            None,
            "ERROR: 'edits' must be a non-empty list of {old_string, new_string} objects.",
            [],
        )

    text = raw
    notes: list[str] = []
    for idx, edit in enumerate(edits, start=1):
        if not isinstance(edit, dict):
            return None, f"ERROR: edit #{idx} is not an object. Nothing written.", []
        old = edit.get("old_string")
        new = edit.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str):
            return (
                None,
                f"ERROR: edit #{idx} is missing old_string or new_string. Nothing written.",
                [],
            )
        new_text, label, error = _plan_edit(text, old, new, bool(edit.get("replace_all", False)))
        if new_text is None:
            why = error.removeprefix("ERROR: ")
            if error == _EDIT_NOT_FOUND:
                why = "old_string not found"
                if text is not raw and _plan_edit(raw, old, new, True)[0] is not None:
                    why += f": an edit before #{idx} already changed that text"
            return (
                None,
                (
                    f"ERROR: edit #{idx} of {len(edits)} failed: {why}.\n"
                    f"The batch is ATOMIC — nothing was written. Fix edit #{idx} "
                    f"(copy old_string exactly from a recent read_file) and resend the "
                    f"whole batch, or apply it separately with replace_lines."
                ),
                [],
            )
        text = new_text
        notes.append(_loose_note(label))
    return text, "", notes


def t_multi_edit(args: dict, ctx: ToolContext) -> str:
    """Apply MANY edits to a single file in one call. Edits apply in order,
    each against the result of the previous one. The batch is atomic: if any
    edit fails to match, NOTHING is written and the failing edit is named."""
    return apply_change("multi_edit", args, ctx)


# ============================================================================
# notebook_edit — get/insert/replace/delete cells in a Jupyter .ipynb
# ============================================================================


def t_notebook_edit(args: dict, ctx: ToolContext) -> str:
    import json as _json

    path = args["path"]
    op = str(args.get("op", "replace")).strip().lower()  # replace | insert | delete | get
    cell_index = args.get("cell_index")
    new_source = args.get("source")
    requested_cell_type = args.get("cell_type")
    cell_type = (
        ("code" if op == "insert" else None) if requested_cell_type is None else requested_cell_type
    )
    if op not in {"get", "replace", "insert", "delete"}:
        return f"ERROR: unknown op '{op}': use get, replace, insert or delete"
    if cell_type is not None and cell_type not in {"code", "markdown", "raw"}:
        return f"ERROR: invalid cell_type '{cell_type}'"
    if op in ("replace", "insert") and new_source is None:
        # Replacing is the default, and left out this counted as "": it emptied the cell.
        return f"ERROR: missing argument 'source': the text of the cell to {op}"
    if new_source is not None and (
        not isinstance(new_source, (str, list))
        or (isinstance(new_source, list) and any(not isinstance(line, str) for line in new_source))
    ):
        return "ERROR: source must be a string or list of strings"
    # A list of lines, each with its ending: how Jupyter writes it, so a small change stays one.
    source = new_source if isinstance(new_source, list) else (new_source or "").splitlines(True)
    try:
        p = _resolve_contained(path, ctx.root)
        existed = p.exists()
        if existed or op != "insert" or cell_index not in (None, 0, "0"):
            p = _find_file(path, ctx.root)
    except (PathEscapeError, ToolError) as exc:
        return f"ERROR: {exc}"
    raw = ""
    if not existed:
        p.parent.mkdir(parents=True, exist_ok=True)
        nb: dict[str, Any] = {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    else:
        try:
            raw = _read_text_robust(p)
            parsed = _json.loads(raw)
        except _json.JSONDecodeError as exc:
            return f"ERROR: invalid notebook JSON: {exc}"
        except (OSError, ValueError) as exc:
            return f"ERROR: could not read {path}: {exc}"
        if not isinstance(parsed, dict):
            return "ERROR: notebook root must be a JSON object"
        nb = parsed
    raw_cells = nb.setdefault("cells", [])
    if not isinstance(raw_cells, list) or any(not isinstance(cell, dict) for cell in raw_cells):
        return "ERROR: notebook 'cells' must be a list of objects"
    cells: list[dict[str, Any]] = raw_cells

    def index_value(*, required: bool) -> tuple[int | None, str | None]:
        if cell_index is None:
            return (None, "cell_index is required") if required else (None, None)
        if isinstance(cell_index, bool):
            return None, f"cell_index must be an integer, got {cell_index!r}"
        try:
            return int(cell_index), None
        except (TypeError, ValueError):
            return None, f"cell_index must be an integer, got {cell_index!r}"

    def missing(i: int) -> str:
        there = f"{len(cells)} cells, 0 to {len(cells) - 1}" if cells else "no cells"
        return f"ERROR: cell_index {i} out of range: the notebook has {there}"

    if op == "get":
        # This shows the notebook, so it can be edited after it like after read_file.
        _note_file_version(ctx, p)
        if cell_index is None:
            return _truncate(
                "\n\n".join(
                    f"# cell {i} [{c.get('cell_type', '?')}]\n"
                    + (
                        "".join(c.get("source", []))
                        if isinstance(c.get("source"), list)
                        else (c.get("source") or "")
                    )
                    for i, c in enumerate(cells)
                )
            )
        i, error = index_value(required=True)
        if error or i is None:
            return f"ERROR: {error}"
        if not 0 <= i < len(cells):
            return missing(i)
        c = cells[i]
        return f"cell {i} [{c.get('cell_type', '?')}]\n" + (
            "".join(c.get("source", []))
            if isinstance(c.get("source"), list)
            else (c.get("source") or "")
        )

    if not ctx.confirm("notebook edit", f"{op} {path} [cell {cell_index}]"):
        return "ERROR: user denied"

    if op == "replace":
        i, error = index_value(required=True)
        if error or i is None:
            return f"ERROR: {error}"
        if not 0 <= i < len(cells):
            return missing(i)
        cells[i]["source"] = source
        if cell_type:
            cells[i]["cell_type"] = cell_type
            # Jupyter refuses a text cell that still has results, and a code cell without any.
            if cell_type == "code":
                cells[i].setdefault("execution_count", None)
                cells[i].setdefault("outputs", [])
            else:
                cells[i].pop("execution_count", None)
                cells[i].pop("outputs", None)
    elif op == "insert":
        i, error = index_value(required=False)
        if error:
            return f"ERROR: {error}"
        i = len(cells) if i is None else i
        new_cell: dict[str, Any] = {
            "cell_type": cell_type or "code",
            "source": source,
            "metadata": {},
        }
        if (nb.get("nbformat"), nb.get("nbformat_minor")) >= (4, 5):
            new_cell["id"] = uuid.uuid4().hex[:8]
        if cell_type == "code":
            new_cell["execution_count"] = None
            new_cell["outputs"] = []
        cells.insert(max(0, min(i, len(cells))), new_cell)
    elif op == "delete":
        i, error = index_value(required=True)
        if error or i is None:
            return f"ERROR: {error}"
        if not 0 <= i < len(cells):
            return missing(i)
        del cells[i]

    # The same precondition every other write path has; this was the one tool
    # left outside it, and `op=delete, cell_index=3` on a notebook never opened
    # is exactly the edit-from-a-guess it exists for. Checked here rather than
    # before the parse so a malformed cell_index still reports itself instead of
    # being masked by "read it first".
    if existed:
        blocked = _stale_file_error(ctx, p, path)
        if blocked:
            return blocked

    # Written the way it was: escaping every accent or changing the indentation would make one
    # changed cell a change to the whole file.
    indent = re.match(r"\{\r?\n([ \t]+)", raw)
    rendered = _json.dumps(nb, indent=indent[1] if indent else 1, ensure_ascii=False)
    rendered = _restore_eol(raw, rendered + ("\n" if not raw or raw.endswith("\n") else ""))
    try:
        _write_text_raw(p, rendered)
    except OSError as exc:
        return f"ERROR: {_not_saved(path, p, exc)}"
    _record_edit(ctx, p, raw, rendered, "edit" if existed else "create")
    return f"OK: {op} on {path} (now {len(cells)} cells)"


# ============================================================================
# push_workspace / pop_workspace — push/pop the workspace stack
#
# These were called enter_worktree / exit_worktree, which was a straight
# lie: nothing here runs `git worktree add`, creates a branch, or cleans
# anything up. It is a directory stack. The old name led the model to plan
# around a git isolation it was never getting.
# ============================================================================


def t_push_workspace(args: dict, ctx: ToolContext) -> str:
    try:
        p = folder_to_open(args, ctx)
    except ToolError as exc:
        return f"ERROR: {exc}"
    state = getattr(ctx, "state", None)
    if state is None:
        ctx.root = p
        return f"OK: workspace set to {p} (no state for stack)"
    stack = list(getattr(state, "worktree_stack", []) or [])
    stack.append(str(ctx.root))
    state.update(worktree_stack=stack, workspace=p)
    ctx.root = p
    return f"OK: workspace now {p}  (stack depth {len(stack)})"


def t_pop_workspace(args: dict, ctx: ToolContext) -> str:
    from pathlib import Path

    state = getattr(ctx, "state", None)
    if state is None:
        return "ERROR: worktree stack not available"
    stack = list(getattr(state, "worktree_stack", []) or [])
    if not stack:
        return "ERROR: worktree stack is empty (no push_workspace to pop)"
    prev = stack.pop()
    state.update(worktree_stack=stack, workspace=Path(prev))
    ctx.root = Path(prev)
    return f"OK: workspace restored to {prev}"


# ============================================================================
# powershell — run a command via pwsh / powershell.exe
# ============================================================================


# What is set before a command. UTF-8, or Turkish letters arrive in the console's old code page. No
# progress bars, because with nobody to draw them for they come out as pages of XML. And room: a
# table is made to fit the window that nobody sees, 120 letters, so a list of files came with half
# of each path and "…", or without its last columns. The PowerShell that every PC has divides the
# room evenly among the columns, so it has to be a lot of it.
_BEFORE = (
    "try{[Console]::OutputEncoding=[Text.Encoding]::UTF8}catch{};"
    "$ProgressPreference='SilentlyContinue';"
    "&{try{$s=$Host.UI.RawUI.BufferSize;$s.Width=1000;$s.Height=300;"
    "$Host.UI.RawUI.BufferSize=$s}catch{}}"
)
# And after it. PowerShell ends with 1 whatever a program ended with.
_AFTER = "if(!$? -and $LASTEXITCODE){exit $LASTEXITCODE}"
# Where a script has these, they have to come first, with nothing but comments before them.
_COMMENTS = r"(?:\s|#[^\n]*(?:\n|$)|<#.*?#>)*"
_USING = re.compile(
    rf"(?:{_COMMENTS}using\s+(?:namespace|module|assembly)\s[^\n;]+(?:[;\n]|$))+", re.I | re.S
)
_PARAM = re.compile(rf"{_COMMENTS}(?:\[CmdletBinding\b|param\s*\()", re.I | re.S)


def _whole_script(cmd: str, version_5: bool = True) -> str:
    """The command with what goes before it.

    On a line of its own, because an error shows the line it is in. PowerShell 7 shows none for a
    script of one line. `using` and `param` are only allowed at the start, so with ours in front of
    them a correct script failed, with an error about words the model had never written.
    """
    using = _USING.match(cmd)
    begins = using.end() if using else 0
    rest = cmd[begins:]
    if _PARAM.match(rest):
        rest = f"& {{\n{rest}\n}}"
    between = "\n" if version_5 or "\n" in rest.strip() else ";"
    return f"{cmd[:begins]}\n{_BEFORE}{between}{rest}{between}{_AFTER}".lstrip("\n")


def _without_the_room(text: str) -> str:
    """A table without the empty space that a window of that width leaves in it."""
    return re.sub(
        r" +$", "", re.sub(r"(?<=\S) {30,}|^ {60,}", "    ", text, flags=re.M), flags=re.M
    )


def t_powershell(args: dict, ctx: ToolContext) -> str:
    from . import processes

    pwsh = processes.program("pwsh") or processes.program("powershell")
    if not pwsh:
        return "ERROR: PowerShell not installed (pwsh / powershell.exe not on PATH)"
    cmd = args["command"]
    if not ctx.confirm("PowerShell command", cmd):
        return "ERROR: user denied command"
    from pathlib import Path

    from . import sandbox as _sandbox
    from .tools import (
        command_result,
        end_on_windows,
        ended_result,
        left_open,
        not_started,
        seconds_argument,
        shell_sandbox_settings,
        stop_requested,
    )

    timeout = seconds_argument(args, 120)
    cfg = getattr(getattr(ctx, "engine", None), "config", None)
    enabled, network = shell_sandbox_settings(ctx, args)
    enabled = enabled and _sandbox.backend(cfg) == "appcontainer"
    script = _whole_script(cmd, version_5=Path(pwsh).stem.lower() != "pwsh")
    try:
        # Confined like run_bash when the Windows sandbox is on; otherwise a
        # PowerShell call would be the way around it. Elsewhere PowerShell has
        # never been wrapped (a pwsh under Seatbelt/bubblewrap is untested), so
        # those platforms keep running it as before.
        proc, _note = _sandbox.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-Command", script],
            False,
            cwd=Path(ctx.root),
            timeout=timeout,
            network=network,
            enabled=enabled,
            config=cfg,
            stop=stop_requested(ctx),
            leave_windows=True,
        )
    except (subprocess.TimeoutExpired, processes.Stopped) as exc:
        return ended_result(exc)
    except OSError as exc:
        return not_started(exc, cmd, Path(ctx.root), "appcontainer" if enabled else "none")
    code, said = end_on_windows(cmd, proc.returncode, proc.stdout + proc.stderr)
    return command_result(
        code,
        [("stdout", _without_the_room(proc.stdout)), ("stderr", proc.stderr)],
        notes=[*said, *left_open(proc)],
    )


# ============================================================================
# agent_call / agent_call_async — fork a sub-agent on a fresh conversation
# ============================================================================


class UnknownToolGroup(ValueError):
    """A `tools=` argument naming something that is not a group."""


def _requested_groups(args: dict) -> set[str] | None:
    """The `tools` argument as a set of group names, or None to inherit.

    Raises on an unrecognised name rather than falling back. This used to drop
    unknown entries and return None for "nothing left", which meant *inherit
    everything* — so `tools=["read-only"]`, `tools=["file"]`, or any plausible
    name a model invented silently granted the full toolset instead of
    narrowing. A restriction argument has to fail closed.
    """
    from .tools import TOOL_GROUPS, resolve_groups

    raw = args.get("tools")
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.replace(",", " ").split()]
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    wanted = resolve_groups(str(g) for g in raw)
    unknown = sorted(g for g in wanted if g not in TOOL_GROUPS)
    if unknown:
        raise UnknownToolGroup(
            f"unknown tool group(s): {', '.join(unknown)}. "
            f"Valid groups: {', '.join(sorted(TOOL_GROUPS))}"
        )
    return set(wanted)


def t_agent_call(args: dict, ctx: ToolContext) -> str:
    engine = getattr(ctx, "engine", None)
    if engine is None:
        return "ERROR: engine not available for sub-agent"
    try:
        groups = _requested_groups(args)
    except UnknownToolGroup as exc:
        return f"ERROR: {exc}"
    from .subagent import why_no_helper

    if why := why_no_helper(engine.state, groups):
        return f"ERROR: {why}"
    # It ran on to its own end after Stop, and the chat took no message until then.
    stopping = getattr(engine, "stopping", None)
    return _helper_result(engine, args, groups, ctx.progress or (lambda _: None), stopping)


def _helper_result(
    engine, args: dict, groups: set[str] | None, say: Callable[[str], None], stop_asked=None
) -> str:
    """Have a helper do the job, and what its chat reads about it. *say* hears of every step.

    What the child did, not just what it concluded. A sub-agent used to report
    a paragraph of prose with no way to tell whether it had read the right
    files, run anything, or simply made the answer up.
    """
    from .subagent import Trace, fork_subagent

    trace = Trace()

    def follow(kind: str, data: dict) -> None:
        before = trace.now
        trace.note(kind, data)
        if trace.now != before:
            say(textwrap.shorten(trace.now, 100, placeholder="\u2026"))

    answer = fork_subagent(
        engine,
        args["prompt"],
        model=args.get("model"),
        title=args.get("title", "subagent"),
        tool_groups=groups,
        on_event=follow,
        stop_asked=stop_asked,
    )
    if not answer.startswith("ERROR: "):
        # A line of its own, because an answer can begin in any way, also with "ERROR".
        answer = f"OK: the helper's answer:\n{answer}"
    did = str(trace)
    return _truncate(answer) + (f"\n\n{did}" if did else "")


def t_agent_call_async(args: dict, ctx: ToolContext) -> str:
    engine = getattr(ctx, "engine", None)
    bg = getattr(ctx, "background", None)
    if engine is None or bg is None:
        return "ERROR: engine/background not available"
    from .engine import _summarize_args
    from .subagent import why_no_helper

    try:
        groups = _requested_groups(args)
    except UnknownToolGroup as exc:
        return f"ERROR: {exc}"
    if why := why_no_helper(engine.state, groups):
        return f"ERROR: {why}"

    job_id = bg.submit_dream(
        args["prompt"],
        lambda job: _helper_result(engine, args, groups, job.say),
        chat=getattr(engine, "session_id", None) or "",
        title=_summarize_args("agent_call_async", args),
    )
    return (
        f"OK: a helper has started on it in the background ({job_id}). Its answer comes to this "
        "chat by itself when it is done, and the user sees it here too. Don't wait for it."
    )


# ============================================================================
# Persistent task graph writers + briefs (readers live in cagentic.tools)
# ============================================================================


def _task_graph(ctx: ToolContext):
    return getattr(ctx, "tasks", None)


def _task_details(args: dict, tg: Any) -> tuple[dict, str]:
    """What a call says about a task besides its title, or what is wrong with it."""
    details: dict[str, Any] = {
        key: args[key].strip()
        for key in ("description", "result", "worktree")
        if isinstance(args.get(key), str)
    }
    if said := args.get("status"):
        details["status"] = status_of(said)
        if not details["status"]:
            states = "pending, active, done, blocked, failed, cancelled"
            return {}, f"ERROR: status is one of {states}, and not '{said}'"
    after = []
    for dep in args.get("deps") or []:
        # By its title as well. One that isn't there was kept, and nothing ever came after it.
        found, problem = _which("task", {"id": dep}, _task_items(tg)) if dep else ("", "")
        if problem:
            return {}, problem
        after += [found] if found else []
    if after or args.get("deps") == []:
        details["deps"] = after
    return details, ""


def t_task_create(args: dict, ctx: ToolContext) -> str:
    tg = _task_graph(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    title = " ".join(str(args.get("title") or "").split())
    if not title:
        return "ERROR: missing argument 'title': what there is to do"
    details, problem = _task_details(args, tg)
    if problem:
        return problem
    parent = _which("task", {"id": args.get("parent_id")}, _task_items(tg))[0] or None
    # Asked a second time, or after the first answer was lost: one task, not two.
    again = next(
        (
            t
            for t in tg.list()
            if t.status in OPEN and t.parent_id == parent and t.title.casefold() == title.casefold()
        ),
        None,
    )
    if again:
        tg.update(again.id, **details)
        return f"OK: created {again.id}  {title}  (it was on the list already)"
    task = tg.create(
        title=title,
        description=details.pop("description", ""),
        deps=details.pop("deps", []),
        parent_id=parent,
        worktree=details.pop("worktree", "") or None,
    )
    if details:  # it has begun already, or is over
        task = tg.update(task.id, **details)
    return f"OK: created {task.short(about=False)}"


def t_task_update(args: dict, ctx: ToolContext) -> str:
    tg = _task_graph(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    tid, problem = _which("task", args, _task_items(tg))
    changes, wrong = _task_details(args, tg)
    if problem or wrong:
        return problem or wrong
    # Without an id, the title is what says which one it is.
    if args.get("id") and str(args.get("title") or "").strip():
        changes["title"] = " ".join(str(args["title"]).split())
    if not changes:
        return "ERROR: nothing to change: give a status, title, description, result or deps"
    changed = tg.update(tid, **changes)
    if not changed:
        return f"ERROR: no task {tid}"
    return f"OK: {changed.short(about=False)}"


def t_task_delete(args: dict, ctx: ToolContext) -> str:
    tg = _task_graph(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    tid, problem = _which("task", args, _task_items(tg))
    task = tg.get(tid)
    if not task or not tg.delete(tid):
        return problem or f"ERROR: no task {tid}"
    return f"OK: deleted: {task.title}"


def t_task_stop(args: dict, ctx: ToolContext) -> str:
    """End a background job, or mark a task cancelled."""
    job, problem = job_meant(args, ctx)
    if job is not None:
        bg: Any = ctx.background
        was_running = job.status == "running"
        job = bg.stop(job.id)
        if job.status == "running":
            return f"ERROR: {job.id} is still running: it did not end when asked to"
        return job_told(job, "stopped" if was_running else "")
    tg = _task_graph(ctx)
    tid, no_task = _which("task", args, _task_items(tg)) if tg else ("", "")
    task = tg.update(tid, status="cancelled") if tid else None
    if task:
        return f"OK: {task.id}  {task.title}  (cancelled)"
    return f"{problem}\n{no_task.removeprefix('ERROR: ')}".rstrip()


def t_brief(args: dict, ctx: ToolContext) -> str:
    """Store/retrieve a short markdown brief on the session state."""
    state = getattr(ctx, "state", None)
    if state is None:
        return "ERROR: state not available"
    # Without a text there is nothing to keep, so it is asked for. That call, and any op it didn't
    # know ("read"), used to put an empty note in the place of the one that was wanted.
    op = args.get("op") or ("get" if args.get("content") is None else "set")
    name = args["name"]
    if op == "get":
        return state.briefs.get(name, f"(no brief named '{name}')")
    if op == "list":
        return (
            "\n".join(f"- {k}  ({len(v)} chars)" for k, v in state.briefs.items()) or "(no briefs)"
        )
    if op == "delete":
        state.briefs.pop(name, None)
        state.update(briefs=dict(state.briefs))
        return f"OK: deleted brief '{name}'"
    if op != "set":
        return f"ERROR: unknown op '{op}' (use set, get, list or delete)"
    text = args.get("content") or ""
    state.briefs[name] = text
    state.update(briefs=dict(state.briefs))
    return f"OK: brief '{name}' saved ({len(text)} chars)"


# ============================================================================
# Teams + mailboxes + coordinator — multi-agent collaboration
# ============================================================================


def _teams(ctx: ToolContext):
    return getattr(ctx, "teams", None)


def _team_named(args: dict, reg: Any) -> str:
    """The team a call is about. With a single one there is nothing to choose."""
    teams = reg.list_teams()
    if not args.get("team") and len(teams) == 1:
        return teams[0]
    if not args.get("team"):
        raise ToolError("missing argument 'team'. There is: " + (", ".join(teams) or "none yet"))
    asked = str(args["team"]).strip()
    return next((team for team in teams if team.casefold() == asked.casefold()), asked)


def _teammate_meant(args: dict, reg: Any, key: str = "name") -> tuple[Any, str]:
    """The teammate a call is about, or what to say."""
    team = _team_named(args, reg)
    if not args.get(key):
        raise ToolError(f"missing argument '{key}': the name of the teammate")
    tm = reg.get_teammate(team, str(args[key]))
    there = ", ".join(m.name for m in reg.list_teammates(team)) or "nobody"
    return tm, "" if tm else f"ERROR: no teammate {args[key]} on {team}. There is: {there}"


def t_team_create(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    name = args["name"]
    reg.create_team(name)
    return f"OK: {name} is there\n[teammate_create adds somebody to it]"


def t_team_delete(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    name = args["name"]
    if not ctx.confirm("delete team", f"team {name} and all its teammates"):
        return "ERROR: user denied"
    return "OK: deleted" if reg.delete_team(name) else f"ERROR: no team {name}"


def t_team_list(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    teams = reg.list_teams()
    if not teams:
        return "(no teams)"
    out: list[str] = []
    for t in teams:
        members = reg.list_teammates(t)
        out.append(f"{t}  ({len(members)} member{'s' if len(members) != 1 else ''})")
        for m in members:
            out.append(f"  - {m.short()}")
    return "\n".join(out)


def t_teammate_create(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    team, name = _team_named(args, reg), str(args["name"]).strip()
    role, skills = str(args.get("role") or "").strip(), _as_tag_list(args.get("skills"))
    if tm := reg.get_teammate(team, name):
        # Added a second time there were two of that name, and mail went to either.
        tm.role, tm.skills = role or tm.role, skills or tm.skills
        reg.update_teammate(tm)
        return f"OK: {tm.name}  (was on the team {tm.team} already)"
    reg.add_teammate(team, name, role, skills)
    return f"OK: {name} is on the team {team} now"


def t_teammate_delete(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    tm, problem = _teammate_meant(args, reg)
    if tm is None or not reg.delete_teammate(tm.team, tm.id):
        return problem or f"ERROR: {args['name']} could not be removed"
    return f"OK: {tm.name} is not on the team {tm.team} any more"


def t_teammate_list(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    members = reg.list_teammates(args.get("team"))
    if not members:
        return "(no teammates)"
    return "\n".join(m.short() for m in members)


def t_send_message(args: dict, ctx: ToolContext) -> str:
    """Request/response across teammates via mailboxes."""
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    content = str(args.get("content") or "").strip()
    if not content:
        return "ERROR: missing argument 'content': what to tell the teammate"
    tm, problem = _teammate_meant(args, reg, "to")
    if tm is None:
        return problem
    kind = args.get("kind") or "msg"
    reg.deliver(tm.team, tm.id, args.get("from") or "lead", content, kind=kind)
    return (
        f"OK: {tm.name} has it\n"
        "[Nobody reads it by itself: coordinator_run has the team work, and brings the answer.]"
    )


def t_inbox(args: dict, ctx: ToolContext) -> str:
    reg = _teams(ctx)
    if reg is None:
        return "ERROR: team registry not available"
    tm, problem = _teammate_meant(args, reg)
    if tm is None:
        return problem
    if not tm.mailbox:
        return f"{tm.team}/{tm.name}: inbox empty"
    out = [f"{tm.team}/{tm.name}: {len(tm.mailbox)} message(s)"]
    for i, m in enumerate(tm.mailbox, 1):
        head = (str(m.get("content") or "").splitlines() or [""])[0][:160]
        out.append(f"  {i}. [{m.get('kind', 'msg')}] from {m.get('from', '?')}: {head}")
    return "\n".join(out)


def _team_works(args: dict, ctx: ToolContext, rounds: int, most: int) -> str:
    """Have the teammates answer their mail, and pass on what they say.

    Of an answer only the first line came back, and of several rounds none: the team had worked,
    and the chat never heard what it had found.
    """
    engine, reg = getattr(ctx, "engine", None), _teams(ctx)
    if engine is None or reg is None:
        return "ERROR: engine not available"
    from .coordinator import tick as _coordinator_tick

    team = _team_named(args, reg) if args.get("team") else None
    stopping = getattr(engine, "stopping", None)
    results: list[Any] = []
    for _ in range(max(1, rounds)):
        found = _coordinator_tick(
            engine,
            team=team,
            # Only when it was asked for. The default took any open task there was, "Renew my
            # passport" from another chat too, and ticked it off once somebody had answered.
            auto_claim=bool(args.get("auto_claim", False)),
            max_per_teammate=most,
            say=ctx.progress or (lambda _: None),
            stop_asked=stopping,
        )
        results += found
        if not found or any(r.failed for r in found) or (stopping is not None and stopping()):
            break
    if not results:
        return "(no mail for anybody: send_message gives a teammate something to do)"
    if all(r.failed for r in results):
        return "\n\n".join(dict.fromkeys(f"{r.answer} ({r.teammate})" for r in results))
    who = list(dict.fromkeys(r.teammate.partition("/")[2] for r in results if not r.failed))
    parts = [
        f"{r.teammate}{' could not answer' if r.failed else ''}:\n"
        f"{r.answer.removeprefix('ERROR: ')}" + (f"\n\n{r.did}" if r.did else "")
        for r in results
    ]
    return _truncate(f"OK: {', '.join(who)} answered\n" + "\n\n".join(parts))


def t_coordinator_tick(args: dict, ctx: ToolContext) -> str:
    return _team_works(args, ctx, 1, int(args.get("max_per_teammate") or 1))


def t_coordinator_run(args: dict, ctx: ToolContext) -> str:
    """Tick repeatedly until everyone is idle (or `max_rounds` reached)."""
    return _team_works(args, ctx, int(args.get("max_rounds") or 5), 1)


# ============================================================================
# Registry
# ============================================================================

CODING_TOOLS = {
    "check_syntax": t_check_syntax,
    "multi_edit": t_multi_edit,
    "notebook_edit": t_notebook_edit,
    "push_workspace": t_push_workspace,
    "pop_workspace": t_pop_workspace,
    "powershell": t_powershell,
    "agent_call": t_agent_call,
    "agent_call_async": t_agent_call_async,
    "task_create": t_task_create,
    "task_update": t_task_update,
    "task_delete": t_task_delete,
    "task_stop": t_task_stop,
    "brief": t_brief,
    "team_create": t_team_create,
    "team_delete": t_team_delete,
    "team_list": t_team_list,
    "teammate_create": t_teammate_create,
    "teammate_delete": t_teammate_delete,
    "teammate_list": t_teammate_list,
    "send_message": t_send_message,
    "inbox": t_inbox,
    "coordinator_tick": t_coordinator_tick,
    "coordinator_run": t_coordinator_run,
}


CODING_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "check_syntax",
            "description": (
                "Check that files (paths) or a snippet (content + language) still parse, "
                "without running them. Use it after editing code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Files to check (absolute or workspace-relative).",
                    },
                    "path": {
                        "type": "string",
                        "description": "Single-file convenience alias for 'paths'.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Inline source to check instead of a file.",
                    },
                    "language": {
                        "type": "string",
                        "description": "Force language (python|json|yaml|javascript|typescript|bash|go|rust|toml|html|xml|css). Required with 'content'.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multi_edit",
            "description": (
                "Make several edits in one file: a list of {old_string, new_string}, "
                "applied in order. If one doesn't fit, nothing is written."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": {"type": "string"},
                                "new_string": {"type": "string"},
                                "replace_all": {"type": "boolean"},
                            },
                            "required": ["old_string", "new_string"],
                        },
                    },
                    "allow_empty": {"type": "boolean"},
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notebook_edit",
            "description": "Get/insert/replace/delete a cell in a Jupyter .ipynb file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "op": {"type": "string", "enum": ["get", "insert", "replace", "delete"]},
                    "cell_index": {"type": "integer"},
                    "source": {"type": "string"},
                    "cell_type": {"type": "string", "enum": ["code", "markdown", "raw"]},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "push_workspace",
            "description": (
                "Switch to the folder `path` and remember this one; pop_workspace goes "
                "back. Only the folder changes: no git worktree, no branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "create": {"type": "boolean"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pop_workspace",
            "description": "Pop the workspace stack and restore the previous working directory.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "powershell",
            "description": "Run a command via pwsh / powershell.exe (Windows or PowerShell Core). Asks for approval like run_bash.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "agent_call",
            "description": (
                "Hand a helper a job that means reading a lot, and get its answer. It sees "
                "nothing of this chat, so `prompt` says everything. It can look things up, but "
                "not ask the user or change what needs their approval. Several that only use the "
                "web work side by side."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "The whole job, with the paths, names and addresses it needs.",
                    },
                    "title": {
                        "type": "string",
                        "description": "The job in a few words, for the user.",
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Only these kinds of tools, e.g. ['files', 'web'].",
                    },
                    "model": {
                        "type": "string",
                        "description": "Only when the user names one.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "agent_call_async",
            "description": (
                "The same as agent_call, in the background: this chat goes on, the user is told "
                "when it is done, and you get its answer with their next message. For when they "
                "ask for that."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "title": {
                        "type": "string",
                        "description": "The job in a few words, for the user.",
                    },
                    "tools": {"type": "array", "items": {"type": "string"}},
                    "model": {"type": "string"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_create",
            "description": "Note down a step of a longer project of yours, for other chats too. deps: the tasks that come first. What the user has to do goes to reminder_add.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "deps": {"type": "array", "items": {"type": "string"}},
                    "parent_id": {"type": "string"},
                    "worktree": {
                        "type": "string",
                        "description": "Optional worktree directory bound to this task.",
                    },
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_update",
            "description": "Update a task. Common: status (pending|active|done|blocked|failed|cancelled) and result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "result": {"type": "string"},
                    "deps": {"type": "array", "items": {"type": "string"}},
                    "worktree": {"type": "string"},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_delete",
            "description": "Delete a task by id.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_stop",
            "description": "End a background job (a server, a watcher), or mark a task cancelled.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "brief",
            "description": "Store / retrieve / list a named markdown brief in this session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["set", "get", "list", "delete"]},
                    "name": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "team_create",
            "description": "Create a team: helpers that stay, each with a role, and remember what you wrote to them.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "team_delete",
            "description": "Delete a team and all its teammates. Requires user approval.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "team_list",
            "description": "List all teams and their teammates.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "teammate_create",
            "description": "Add a teammate to a team. role: who it is and how it works. skills: the kinds of tasks it takes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {"type": "string"},
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                    "skills": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["team", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "teammate_delete",
            "description": "Remove a teammate from a team.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {"type": "string"},
                    "name": {"type": "string"},
                },
                "required": ["team", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "teammate_list",
            "description": "List teammates, optionally filtered to one team.",
            "parameters": {"type": "object", "properties": {"team": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": "Give a teammate something to do. It works on it when you call coordinator_run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {"type": "string"},
                    "to": {"type": "string", "description": "Recipient teammate name or id."},
                    "content": {"type": "string"},
                    "from": {"type": "string", "description": "Sender label. Default 'lead'."},
                    "kind": {"type": "string", "description": "msg | task | question | reply"},
                },
                "required": ["team", "to", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox",
            "description": "Read a teammate's pending mailbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {"type": "string"},
                    "name": {"type": "string"},
                },
                "required": ["team", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "coordinator_tick",
            "description": "Like coordinator_run, but one message for each teammate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {
                        "type": "string",
                        "description": "Limit to one team. Default: all teams.",
                    },
                    "auto_claim": {"type": "boolean"},
                    "max_per_teammate": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "coordinator_run",
            "description": "Have the team work until nobody has mail left, and get their answers. auto_claim=true: also on open tasks from task_list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {"type": "string"},
                    "max_rounds": {"type": "integer"},
                    "auto_claim": {"type": "boolean"},
                },
            },
        },
    },
]


# Languages whose checker runs in-process. The rest — javascript, typescript,
# bash, go, rust — shell out to node/tsc/bash/gofmt/rustc, and spawning `tsc`
# on every edit to a .ts file would make editing unusable. Those stay available
# through check_syntax, which the model calls when it wants them.
_IN_PROCESS_SYNTAX_LANGS = frozenset({"python", "json", "yaml", "toml", "html", "xml", "css"})


def syntax_warning_for(path, text: str) -> str:
    """One line naming a syntax error this edit introduced, or "".

    An edit that leaves a file unparseable used to be silent: the tool reported
    `OK: edited foo.py +3 -1` and the model moved on, discovering the breakage
    later — or not at all, if it never ran the tests. check_syntax could already
    answer this; nothing asked it. Cheap enough to run on every edit because it
    is a parse, in this process, of a string already in memory.
    """
    try:
        lang = _SYNTAX_EXT_LANG.get(str(getattr(path, "suffix", "")).lower())
        if lang not in _IN_PROCESS_SYNTAX_LANGS:
            return ""
        checker = _SYNTAX_CHECKERS.get(lang)
        if checker is None:
            return ""
        ok, message = checker(text, getattr(path, "name", str(path)))
    except Exception:
        # A diagnostic must never be the reason an edit reports failure.
        return ""
    if ok:
        return ""
    return f"\nWARNING: this edit leaves the file unparseable — {message}"
