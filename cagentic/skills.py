"""Skills Cagentic writes for itself: procedures it worked out once and keeps.

A skill used to be something a person wrote by hand and dropped into
`skills/`. This adds the other direction. When the assistant finishes a task
that took real figuring out and will come up again — "how this repo is
released", "how Mete likes his weekly review laid out" — it writes the
procedure down with `skill_save`, and the next session sees it listed in the
system prompt and loads it with `skill`. A skill it used and found wrong, it
fixes the same way.

Format: `skills/<name>/SKILL.md`, a front-matter block (`name`, `description`)
over Markdown instructions. That is the layout Claude's and other agents'
skills use, so a skill written here can be copied to them and theirs dropped in
here; the flat `skills/<name>.md` files Cagentic has always read keep working.

What it trades:

* **The assistant may freely change what it wrote, and only that.** Its own
  skills carry `author: cagentic`; `permissions.py` lets it create or edit
  those in the user's folder without a prompt. A skill the user wrote, or one
  a repository ships in `.cagentic/skills/`, goes through the normal approval
  instead — a committed file changes behaviour for everyone who clones it.
* **Nothing is lost on overwrite.** The previous version goes to
  `skills/.history/` before each change, and delete moves rather than
  unlinks, so a bad rewrite by the model is a file copy away from undone.
* **Quality is checked, not hoped for.** A description is required (it is
  the only thing the model sees when deciding whether to load the skill),
  instructions have a floor and a ceiling, secrets are refused, and a new
  skill that duplicates an existing one is turned back with the name to
  update instead.
"""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .config import config_dir
from .project_scope import _NAME_RX, MAX_BODY_BYTES, project_dir

AUTHOR = "cagentic"
SKILL_FILE = "SKILL.md"
HISTORY_DIR = ".history"

# The description is what the model reads to decide whether to load a skill,
# so it must say *when*; too short can't, too long crowds the prompt list.
MIN_DESCRIPTION = 20
MAX_DESCRIPTION = 240
# Under this it is a note, not a procedure.
MIN_INSTRUCTIONS = 80
MAX_INSTRUCTIONS = 16 * 1024
# Description overlap above which a "new" skill is an existing one again.
DUPLICATE_SIMILARITY = 0.55


class SkillRefused(ValueError):
    """A skill write that was refused, with a reason the model can act on."""


@dataclass
class SkillInfo:
    name: str
    path: Path
    origin: str  # "project" | "user"
    description: str
    author: str
    updated: str


def user_skills_dir() -> Path:
    return config_dir() / "skills"


def base_dir(scope: str, workspace: Path | None) -> Path:
    if scope == "project":
        if workspace is None:
            raise SkillRefused("no workspace for a project skill")
        return project_dir(Path(workspace)) / "skills"
    return user_skills_dir()


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """(fields, body) for a `---`-fenced block of `key: value` lines."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    fields: dict[str, str] = {}
    for line in text[3:end].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip().strip("\"'")
    body = text[end + 4 :].lstrip("\r\n")
    return fields, body


def skill_file(base: Path, name: str) -> Path | None:
    """The file holding skill `name` under `base`, in either layout."""
    for candidate in (
        base / name / SKILL_FILE,
        base / f"{name}.md",
        base / f"{name}.txt",
        base / name,
    ):
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def read_info(path: Path, name: str, origin: str) -> SkillInfo:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:MAX_BODY_BYTES]
    except OSError:
        text = ""
    fields, _body = parse_front_matter(text)
    return SkillInfo(
        name=name,
        path=path,
        origin=origin,
        description=fields.get("description", ""),
        author=fields.get("author", ""),
        updated=fields.get("updated", ""),
    )


def is_own(path: Path | None) -> bool:
    """True when the skill at `path` was written by Cagentic itself."""
    if path is None:
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:2048]
    except OSError:
        return False
    fields, _ = parse_front_matter(head)
    return fields.get("author", "").lower() == AUTHOR


def may_write_unasked(name: str, scope: str, workspace: Path | None) -> bool:
    """Whether a skill write needs no approval: the user's own folder, and
    either a new skill or one Cagentic wrote. Used by permissions.py."""
    if (scope or "user") != "user":
        return False
    clean = str(name or "").strip().lower()
    if not _NAME_RX.match(clean):
        # It will be refused anyway; asking first would only add a prompt.
        return True
    existing = skill_file(user_skills_dir(), clean)
    return existing is None or is_own(existing)


def learned_skills() -> list[SkillInfo]:
    """Skills Cagentic wrote in the user's folder, newest first."""
    base = user_skills_dir()
    out: list[SkillInfo] = []
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return out
    for entry in entries:
        if entry.name.startswith("."):
            continue
        name = entry.stem.lower() if entry.is_file() else entry.name.lower()
        path = skill_file(base, name)
        if path is None or not is_own(path):
            continue
        out.append(read_info(path, name, "user"))
    out.sort(key=lambda s: s.updated, reverse=True)
    return out


def _similar(description: str, exclude: str, workspace: Path | None) -> str | None:
    from .memory import similarity
    from .project_scope import describe_skills

    best, best_score = None, 0.0
    for name, _origin, summary in describe_skills(workspace or Path.cwd()):
        if name == exclude or not summary:
            continue
        score = similarity(summary, description)
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= DUPLICATE_SIMILARITY else None


def _clean_inputs(name: object, description: object, instructions: object) -> tuple[str, str, str]:
    from .memory import looks_secret

    clean_name = re.sub(r"[^a-z0-9_-]+", "-", str(name or "").strip().lower()).strip("-")
    if not _NAME_RX.match(clean_name or ""):
        raise SkillRefused(
            "skill name must be 1-32 characters of lowercase letters, digits, - or _ "
            "(e.g. 'release-checklist')"
        )
    desc = " ".join(str(description or "").split())
    if len(desc) < MIN_DESCRIPTION:
        raise SkillRefused(
            "description is too short. Say what the skill does AND when to use it, "
            "e.g. 'Cut a release of this repo: bump the version, tag, build. Use when "
            "asked to release or publish.'"
        )
    if len(desc) > MAX_DESCRIPTION:
        raise SkillRefused(
            f"description is {len(desc)} characters; keep it under {MAX_DESCRIPTION}"
        )
    body = str(instructions or "").strip()
    if body.startswith("---"):
        # The model sent its own front matter; ours replaces it.
        _fields, body = parse_front_matter(body)
        body = body.strip()
    if len(body) < MIN_INSTRUCTIONS:
        raise SkillRefused(
            "instructions are too thin to be a skill. Write the steps someone would "
            "follow next time: commands, file paths, the order, and the mistakes to avoid."
        )
    if len(body.encode("utf-8")) > MAX_INSTRUCTIONS:
        raise SkillRefused(f"instructions are over {MAX_INSTRUCTIONS // 1024} KB; tighten them")
    if looks_secret(body) or looks_secret(desc):
        raise SkillRefused(
            "the skill appears to contain a password, key or token. Refer to where the "
            "secret is stored (an environment variable, /login) instead of the secret."
        )
    return clean_name, desc, body


def _archive(base: Path, name: str, path: Path) -> None:
    history = base / HISTORY_DIR
    history.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = history / f"{name}-{stamp}.md"
    n = 1
    while target.exists():
        n += 1
        target = history / f"{name}-{stamp}-{n}.md"
    shutil.copy2(path, target)


def save_skill(
    name: object,
    description: object,
    instructions: object,
    *,
    workspace: Path | None = None,
    scope: str = "user",
    replace_similar: bool = False,
) -> tuple[Path, str]:
    """Create or update a skill. Returns (path, "created" | "updated" | "unchanged").

    Raises SkillRefused with a reason the model can act on.
    """
    clean_name, desc, body = _clean_inputs(name, description, instructions)
    scope = "project" if scope == "project" else "user"
    base = base_dir(scope, workspace)
    existing = skill_file(base, clean_name)

    if existing is None and not replace_similar:
        twin = _similar(desc, clean_name, workspace)
        if twin:
            raise SkillRefused(
                f"skill '{twin}' already covers this. Load it with skill op=get, then "
                f"update it by saving under the name '{twin}'."
            )

    today = time.strftime("%Y-%m-%d")
    created = today
    version = 1
    author = AUTHOR
    if existing is not None:
        old_text = existing.read_text(encoding="utf-8", errors="replace")
        fields, old_body = parse_front_matter(old_text)
        if old_body.strip() == body and fields.get("description", "") == desc:
            return existing, "unchanged"
        created = fields.get("created", today)
        try:
            version = int(fields.get("version", "1")) + 1
        except ValueError:
            version = 2
        # A skill the user wrote stays theirs after an approved edit.
        author = fields.get("author", "") or "you"

    text = (
        "---\n"
        f"name: {clean_name}\n"
        f"description: {desc}\n"
        f"author: {author}\n"
        f"created: {created}\n"
        f"updated: {today}\n"
        f"version: {version}\n"
        "---\n\n"
        f"{body}\n"
    )
    if existing is not None:
        _archive(base, clean_name, existing)
        target = existing
    else:
        target = base / clean_name / SKILL_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return target, ("updated" if existing is not None else "created")


def delete_skill(name: object, *, workspace: Path | None = None, scope: str = "user") -> Path:
    """Move a skill into `.history/`. Returns where it went."""
    clean = str(name or "").strip().lower()
    base = base_dir("project" if scope == "project" else "user", workspace)
    path = skill_file(base, clean) if _NAME_RX.match(clean) else None
    if path is None:
        raise SkillRefused(f"no skill '{clean}'")
    _archive(base, clean, path)
    if path.name == SKILL_FILE and path.parent.name == clean:
        shutil.rmtree(path.parent, ignore_errors=True)
    else:
        path.unlink()
    return base / HISTORY_DIR
