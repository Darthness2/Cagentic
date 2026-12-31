"""Per-project configuration under `.cagentic/` in the workspace.

Everything used to live in `~/.config/cagentic/`, which meant a team could not
check agent configuration into version control: prompts, skills and approvals
were per-machine and invisible to everyone else on the repo.

Layout (all optional):

    .cagentic/
        settings.json         shared, committed — permission rules (see 1d)
        settings.local.json   personal, gitignored — overrides the above
        commands/*.md         custom slash commands
        skills/*.md           project skills, shadowing the user's own

Project files take precedence over the user's global ones. A repo saying "use
tabs here" should win over a personal default, and a teammate cloning the repo
should get the project's behaviour without configuring anything.

This module sits above `config` and below everything else: it reads files and
returns plain data, so it can't participate in an import cycle.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from . import text_files

_log = logging.getLogger(__name__)

PROJECT_DIR = ".cagentic"
# A command body is a prompt, not a program — cap it so a stray binary file
# dropped in commands/ can't blow up the context window.
MAX_BODY_BYTES = 64 * 1024


def project_dir(workspace: Path) -> Path:
    return Path(workspace) / PROJECT_DIR


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """(fields, body) of a file that may begin with a `---`-fenced block of `key: value` lines.

    Reads as much of YAML as skills written elsewhere use. A description that began on the line
    below ("description: >") used to reach the model as ">", so it had no idea what the skill
    was for.
    """
    lines = text.lstrip("\ufeff").splitlines(keepends=True)
    closing = (i for i, line in enumerate(lines) if i and line.rstrip() == "---")
    end = next(closing, None) if lines and lines[0].rstrip() == "---" else None
    if end is None:
        return {}, text
    fields: dict[str, str] = {}
    key = ""
    for line in lines[1:end]:
        name, colon, value = line.partition(":")
        if key and line[0] in " \t":
            fields[key] = f"{fields[key]} {line.strip()}".strip()
        elif colon:
            key = name.strip().lower()
            fields[key] = re.sub(r"^[>|][+-]?$", "", value.strip())
    for key, value in fields.items():
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            fields[key] = value[1:-1]
    return fields, "".join(lines[end + 1 :]).lstrip("\r\n")


def discover_commands(workspace: Path) -> dict[str, str]:
    """Custom slash commands defined by the project: name → prompt template.

    The name is the file's, in the form that can be typed: "Release notes.md" is /release-notes.
    It used to be left out for its space, and nothing said why.
    """
    out: dict[str, str] = {}
    try:
        entries = sorted((project_dir(workspace) / "commands").glob("*.md"))
    except OSError:
        return out
    for path in entries:
        name = skill_key(path.stem)
        try:
            if not name or path.stat().st_size > MAX_BODY_BYTES or _leads_out(path, workspace):
                _log.warning("ignoring %s: no name, too large, or a link out of the project", path)
                continue
            out.setdefault(name, text_files.decode(path.read_bytes()))
        except OSError:
            _log.warning("could not read %s", path, exc_info=True)
    return out


def command_in(workspace: Path, message: str) -> tuple[str, str, str] | None:
    """(name, template, arguments) of the project command that a message asks for, like
    "/review src/x.py"."""
    asked = re.match(r"/([^\s/\\]+)(?:\s+|$)", message)
    if asked is None:
        return None
    name = skill_key(asked[1])
    template = discover_commands(workspace).get(name)
    return None if template is None else (name, template, message[asked.end() :].strip())


# A file may also say what it is for in a line before its text.
_DESCRIPTION_LINE = re.compile(r"\A((?:\s|#.*\n|---+[^\S\n]*\n)*)description:(.*)", re.IGNORECASE)


def _declared_summary(body: str) -> str:
    """What a file says it is for, in front matter or in a `description:` line at the top."""
    fields, text = parse_front_matter(body)
    line = _DESCRIPTION_LINE.match(text)
    return fields.get("description") or (line[2].strip() if line else "")


def command_summary(body: str) -> str:
    """One-line description for /help and the completion popup.

    Prefers a YAML-ish `description:` line, then the first non-heading line of
    prose — so a command file can either declare its summary or just start with
    a sentence, and both read correctly in the catalog.
    """
    if declared := _declared_summary(body):
        return declared[:80]
    # Skip fenced blocks entirely, not just their markers — otherwise the
    # first line of a shell example becomes the command's description.
    in_fence = False
    for line in parse_front_matter(body)[1].splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or stripped.startswith(("#", "---", ">")):
            continue
        return stripped[:80]
    return "project command"


def render_command(body: str, arguments: str) -> str:
    """Substitute the caller's arguments into a command template.

    `$ARGUMENTS` is replaced wherever it appears; a template that doesn't
    mention it gets the arguments appended, so `/review src/x.py` does the
    obvious thing even for a body that never anticipated an argument.
    """
    # What it says about itself is for the catalog, not for the model.
    text = _DESCRIPTION_LINE.sub(r"\1", parse_front_matter(body)[1]).strip()

    arguments = (arguments or "").strip()
    if "$ARGUMENTS" in text:
        return text.replace("$ARGUMENTS", arguments).strip()
    if arguments:
        return f"{text}\n\n{arguments}"
    return text


# name -> summary, keyed by a cheap signature of the commands directory.
_SUMMARY_CACHE: dict[str, tuple[tuple, dict[str, str]]] = {}


def _dir_signature(directory: Path) -> tuple:
    """(name, mtime, size) per file — catches adds, removes and edits.

    Cheaper than reading the bodies, which is what discover_commands does and
    what the completion popup must not do on every keystroke.
    """
    try:
        return tuple(
            sorted(
                (e.name, int(e.stat().st_mtime_ns), e.stat().st_size)
                for e in os.scandir(directory)
                if e.is_file() and e.name.endswith(".md")
            )
        )
    except OSError:
        return ()


def command_summaries(workspace: Path) -> dict[str, str]:
    """Project command names and their one-line summaries, for the popup.

    Separate from discover_commands because the popup wants labels on every
    keystroke and the dispatcher wants a body once per invocation. The cache is
    invalidated by the directory's own contents rather than a timer, so a
    command file added mid-session shows up as soon as it exists.
    """
    directory = project_dir(workspace) / "commands"
    key = str(directory)
    signature = _dir_signature(directory)
    cached = _SUMMARY_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    summaries = {name: command_summary(body) for name, body in discover_commands(workspace).items()}
    _SUMMARY_CACHE[key] = (signature, summaries)
    return summaries


# A skill's description says what it does *and when to use it*; that is the
# only thing the model reads before deciding to load one, so it gets more room
# than a slash command's 80-character label.
SKILL_SUMMARY_CHARS = 240

# What a folder of skills that was cloned or unpacked also has in it. One of these is a skill
# only if it says what it is for.
_ABOUT_FILES = {"readme", "license", "licence", "changelog", "contributing", "notice", "security"}


def skill_summary(body: str) -> str:
    """The `description:` from a skill's front matter, else command_summary()."""
    description = parse_front_matter(body)[0].get("description")
    return description[:SKILL_SUMMARY_CHARS] if description else command_summary(body)


def skill_key(name: str) -> str:
    """A skill's name however it is written: "Meeting Notes", "meeting_notes", "meeting-notes"."""
    from .sessions import fold

    return re.sub(r"[\W_]+", "-", fold(re.sub(r"\.(md|markdown|txt)$", "", name.strip()))).strip(
        "-"
    )


# Standing instructions for whoever works in a folder.
_INSTRUCTION_FILES = ("CAGENTIC.md", "AGENTS.md", ".cagentic.md")
# The same, as many projects have them: written for Claude Code only. Read where there is none of
# the others, because a project that has both says the same thing in both.
_INSTRUCTIONS_ELSEWHERE = "CLAUDE.md"


def instruction_files(workspace: Path, home: Path) -> list[Path]:
    """The files that say how to work in `workspace`, the nearest first: its own and those of the
    folders above it, up to the user's home."""
    folder, home = Path(workspace).resolve(), Path(home).resolve()
    names = {*_INSTRUCTION_FILES, _INSTRUCTIONS_ELSEWHERE}
    found: dict[str, Path] = {}
    while True:
        here = [name for name in _INSTRUCTION_FILES if os.path.isfile(folder / name)]
        if not here and os.path.isfile(folder / _INSTRUCTIONS_ELSEWHERE):
            here = [_INSTRUCTIONS_ELSEWHERE]
        for name in here:
            path = folder / name
            real = os.path.realpath(path)
            if _leads_out(path, folder) and os.path.basename(real) not in names:
                # A clone can carry a link to a private file, see skills_in.
                _log.warning("ignoring %s: it leads out of %s", path, folder)
                continue
            found.setdefault(real, path)  # one of them is often a link to another
        if folder in (home, folder.parent):
            return list(found.values())
        folder = folder.parent


def _head(path: Path) -> str:
    """The beginning of a file, enough of it for what it says about itself."""
    try:
        with open(path, "rb") as fh:
            return text_files.decode(fh.read(MAX_BODY_BYTES))
    except OSError:
        return ""


def _leads_out(path: Path, root: Path) -> bool:
    """Whether `path` is a link to somewhere outside `root`."""
    real, inside = (os.path.normcase(os.path.realpath(p)) for p in (path, root))
    return not real.startswith(inside.rstrip(os.sep) + os.sep)


def skills_in(base: Path, root: Path | None = None) -> dict[str, tuple[str, Path]]:
    """The skills in one folder, {key: (name, file)}, leaving out links that lead out of `root`.

    Listing them for the model, loading one and finding out whether there is one already all go
    by this. They were separate searches that disagreed: "Meeting Notes.md", LICENSE and a zip
    file were offered to the model, and loading any of them failed.
    """
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return {}
    found: list[tuple[int, str, Path]] = []
    for entry in entries:
        # `.history/` holds the previous versions of skills Cagentic rewrote.
        if entry.name.startswith("."):
            continue
        # `<name>/SKILL.md` is the layout Claude's and other agents' skills use, and the one
        # Cagentic writes its own skills in; the flat files are the original one and keep working.
        rank, name, path = 0, entry.name, entry / "SKILL.md"
        if entry.is_dir():
            if not path.is_file():
                path = entry / "skill.md"
        else:
            suffixes = (".md", ".markdown", ".txt", "")
            if entry.suffix.lower() not in suffixes:
                continue
            rank, name, path = 1 + suffixes.index(entry.suffix.lower()), entry.stem, entry
        if not path.is_file():
            continue
        if root is not None and _leads_out(path, root):
            # A clone can carry a link to a private file, and what it says would go to the model.
            _log.warning("ignoring %s: it leads out of %s", path, root)
            continue
        if name.lower() in _ABOUT_FILES and not _declared_summary(_head(path)):
            continue
        found.append((rank, re.sub(r"\s+", "-", name.strip().lower()), path))
    out: dict[str, tuple[str, Path]] = {}
    for _rank, name, path in sorted(found):
        if key := skill_key(name):
            out.setdefault(key, (name, path))
    return out


def _reachable_skills(workspace: Path) -> list[tuple[str, dict[str, tuple[str, Path]]]]:
    """The project's skills, then the user's own. A repo that ships `.cagentic/skills/review.md`
    should get *its* review process, not whatever the individual developer happens to have."""
    from .config import config_dir

    return [
        ("project", skills_in(project_dir(workspace) / "skills", Path(workspace))),
        ("user", skills_in(config_dir() / "skills")),
    ]


def find_skill(workspace: Path, name: str) -> Path | None:
    """Locate a skill, preferring the project's copy over the user's."""
    key = skill_key(name or "")
    for _origin, skills in _reachable_skills(workspace):
        if key in skills:
            return skills[key][1]
    return None


def list_skills(workspace: Path) -> list[tuple[str, str]]:
    """(name, origin) for every reachable skill, project first."""
    return [(name, origin) for name, origin, _summary in describe_skills(workspace)]


def describe_skills(workspace: Path) -> list[tuple[str, str, str]]:
    """(name, origin, summary) for every reachable skill, project first.

    The summary is what makes skills usable at all. Without it the model saw a
    bare list of filenames and had to guess from the name whether `review` meant
    a code review, a performance review, or a restaurant one — so in practice it
    guessed "not relevant" and never called them.
    """
    seen: dict[str, tuple[str, str, str]] = {}
    for origin, skills in _reachable_skills(workspace):
        for key, (name, path) in skills.items():
            if key not in seen:
                # First writer wins: the project's copy shadows the user's.
                seen[key] = (name, origin, skill_summary(_head(path)))
    return sorted(seen.values())


def apply_project_settings(state, cfg: dict | None = None) -> list[str]:
    """Apply the workspace's own `.cagentic/settings.*.json` to live state.

    Returns one human-readable line per setting applied, so the caller can say
    what a directory did rather than changing behaviour silently.

    Only a deliberately small surface is honoured, and the two files are not
    equally trusted:

    * `tool_groups` and `model` come from either file. Neither can run
      anything: the tool groups only decide which schemas the model is offered,
      and every one of those tools still passes the permission gate.
    * `mcp.servers` is honoured **only** from a `settings.local.json` that git
      doesn't track. An MCP server is a command line Cagentic spawns, so
      accepting one from a committed file would mean `git clone` could execute
      arbitrary code the first time you opened the directory. That is not a
      trade worth making for the convenience, so a committed file cannot do it
      and says so in the log.
    """
    from .config import get_value, set_for_this_run
    from .permissions import is_own_settings, project_settings

    applied: list[str] = []
    workspace = getattr(state, "workspace", None)
    for filename, data in project_settings(workspace):
        groups = data.get("tool_groups")
        if isinstance(groups, list):
            from .tools import TOOL_GROUPS, resolve_groups

            wanted = resolve_groups(g for g in groups if isinstance(g, str))
            known = {g for g in wanted if g in TOOL_GROUPS}
            if known:
                state.update(tool_groups=known)
                applied.append(f"tool groups: {', '.join(sorted(known))}")

        model = data.get("model")
        if isinstance(model, str) and model.strip() and cfg is not None:
            # This folder's model, not the person's: saving any other setting while in here
            # used to make it the default everywhere.
            set_for_this_run(cfg, "model", model.strip())
            applied.append(f"model: {model.strip()}")

        servers = (
            (data.get("mcp") or {}).get("servers") if isinstance(data.get("mcp"), dict) else None
        )
        if isinstance(servers, dict) and servers:
            if workspace is None or not is_own_settings(filename, workspace):
                _log.warning(
                    "ignoring mcp.servers in %s: an MCP server is a command this would "
                    "spawn, so it is only honoured from a settings.local.json git ignores",
                    filename,
                )
                applied.append(f"ignored mcp.servers in {filename} (committed file)")
            elif cfg is not None:
                existing = get_value(cfg, "mcp.servers")
                existing = existing if isinstance(existing, dict) else {}
                set_for_this_run(cfg, "mcp.servers", {**existing, **servers})
                applied.append(f"mcp servers: {', '.join(sorted(servers))}")
    return applied
