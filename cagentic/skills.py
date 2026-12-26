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
  unlinks, so a bad rewrite by the model is one click on Undo away.
* **Quality is checked, not hoped for.** A description is required (it is
  the only thing the model sees when deciding whether to load the skill),
  instructions have a floor and a ceiling, secrets are refused, and a new
  skill that duplicates an existing one is turned back with the name to
  update instead.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from . import text_files
from .config import config_dir
from .notes import slugify
from .project_scope import find_skill, parse_front_matter, project_dir, skill_key, skills_in

AUTHOR = "cagentic"
SKILL_FILE = "SKILL.md"
HISTORY_DIR = ".history"

# The description is what the model reads to decide whether to load a skill,
# so it must say *when*; too short can't, too long crowds the prompt list.
MIN_DESCRIPTION = 20
MAX_DESCRIPTION = 240
MAX_NAME = 64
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
    version: int = 1
    # "noticed" when it was written down after a chat, with nobody watching.
    source: str = ""


def user_skills_dir() -> Path:
    return config_dir() / "skills"


def base_dir(scope: str, workspace: Path | None) -> Path:
    if scope == "project":
        if workspace is None:
            raise SkillRefused("no workspace for a project skill")
        return project_dir(Path(workspace)) / "skills"
    return user_skills_dir()


def clean_name(name: object) -> str:
    """The name a skill is filed under: "Release Checklist" becomes "release-checklist"."""
    text = str(name or "").replace(".", " ")
    return slugify(text)[:MAX_NAME].strip("-_") if skill_key(text) else ""


def skill_file(base: Path, name: str) -> Path | None:
    """The file holding skill `name` under `base`, in either layout and however it is spelled:
    a person's "Release Checklist.md" is the skill that the model calls "release-checklist"."""
    found = skills_in(base).get(skill_key(name))
    return found[1] if found else None


def _read(path: Path) -> str:
    """In whatever encoding an editor left it."""
    return text_files.decode(path.read_bytes())


def read_info(path: Path, name: str, origin: str) -> SkillInfo:
    try:
        fields, _body = parse_front_matter(_read(path))
    except OSError:
        fields = {}
    return SkillInfo(
        name=name,
        path=path,
        origin=origin,
        description=fields.get("description", ""),
        author=fields.get("author", ""),
        updated=fields.get("updated", ""),
        version=_version(fields),
        source=fields.get("source", ""),
    )


def _version(fields: dict[str, str]) -> int:
    try:
        return int(fields.get("version", "1"))
    except ValueError:
        return 1


def is_own(path: Path | None) -> bool:
    """True when the skill at `path` was written by Cagentic itself."""
    if path is None:
        return False
    try:
        fields, _body = parse_front_matter(_read(path))
    except OSError:
        return False
    return fields.get("author", "").lower() == AUTHOR


def may_write_unasked(name: str, scope: str, workspace: Path | None) -> bool:
    """Whether a skill write needs no approval: the user's own folder, and
    either a new skill or one Cagentic wrote. Used by permissions.py."""
    if (scope or "user") != "user":
        return False
    # By the name it will be filed under. "Release Checklist" was taken for a name that is going
    # to be refused, and then replaced the person's own release-checklist without a question.
    existing = skill_file(user_skills_dir(), clean_name(name))
    return existing is None or is_own(existing)


def texts() -> dict[str, str]:
    """The person's own folder of skills, each as its file has it (Settings > Export everything)."""
    out = {}
    for name, path in skills_in(user_skills_dir()).values():
        with contextlib.suppress(OSError):
            out[name] = _read(path)
    return out


def learned_skills() -> list[SkillInfo]:
    """Skills Cagentic wrote in the user's folder, newest first."""
    out = [
        read_info(path, name, "user")
        for name, path in skills_in(user_skills_dir()).values()
        if is_own(path)
    ]
    out.sort(key=lambda s: s.updated, reverse=True)
    return out


def _similar(description: str, exclude: str, workspace: Path | None) -> str | None:
    from .memory import similarity
    from .project_scope import describe_skills

    best, best_score = None, 0.0
    for name, _origin, summary in describe_skills(workspace or Path.cwd()):
        if skill_key(name) == skill_key(exclude) or not summary:
            continue
        score = similarity(summary, description)
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= DUPLICATE_SIMILARITY else None


def _clean_inputs(name: object, description: object, instructions: object) -> tuple[str, str, str]:
    from .memory import looks_secret

    filed_as = clean_name(name)
    if not filed_as:
        raise SkillRefused("the skill needs a short name, e.g. 'release-checklist'")
    desc = " ".join(str(description or "").split())
    if len(desc) < MIN_DESCRIPTION:
        raise SkillRefused(
            "description is too short. Say what the skill does AND when to use it, "
            "e.g. 'Cut a release of this repo: bump the version, tag, build. Use when "
            "asked to release or publish.'"
        )
    if len(desc) > MAX_DESCRIPTION:
        # Not refused: a local model would write the whole skill once more, which takes minutes.
        desc = desc[: MAX_DESCRIPTION - 1].rsplit(" ", 1)[0] + "…"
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
    if looks_secret(body, steps=True) or looks_secret(desc, steps=True):
        raise SkillRefused(
            "the skill appears to contain a password, key or token. Refer to where the "
            "secret is stored (an environment variable, /login) instead of the secret."
        )
    return filed_as, desc, body


def _kept_as(base: Path, name: str, suffix: str = "") -> Path:
    """Where the version of a skill that is about to go is kept."""
    history = base / HISTORY_DIR
    history.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # Counted over files and folders alike: a skill changed and then removed within one second
    # came back as it was before the change.
    n = 1 + max((n for at, n, _ in _versions(base, name) if at == stamp), default=0)
    return history / (f"{name}-{stamp}" + (f"-{n}" if n > 1 else "") + suffix)


def save_skill(
    name: object,
    description: object,
    instructions: object,
    *,
    workspace: Path | None = None,
    scope: str = "user",
    replace_similar: bool = False,
    source: str = "",
) -> tuple[Path, str]:
    """Create or update a skill. Returns (path, "created" | "updated" | "unchanged").

    Raises SkillRefused with a reason the model can act on.
    """
    filed_as, desc, body = _clean_inputs(name, description, instructions)
    scope = "project" if scope == "project" else "user"
    base = base_dir(scope, workspace)
    existing = skill_file(base, filed_as)

    if scope == "user" and existing is None and workspace is not None:
        if find_skill(workspace, filed_as) is not None:
            # The project's goes first, so a copy of the user's own would never be loaded here.
            raise SkillRefused(
                f"'{filed_as}' is a skill of this project. Save it with scope='project' to "
                "change it, or save this one under another name."
            )
    if existing is None and not replace_similar:
        twin = _similar(desc, filed_as, workspace)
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
        fields, old_body = parse_front_matter(_read(existing))
        if old_body.strip() == body and fields.get("description", "") == desc:
            return existing, "unchanged"
        created = fields.get("created", today)
        version = _version(fields) + 1
        # A skill the user wrote stays theirs after an approved edit.
        author = fields.get("author", "") or "you"

    text = (
        "---\n"
        f"name: {filed_as}\n"
        f"description: {desc}\n"
        f"author: {author}\n"
        f"created: {created}\n"
        f"updated: {today}\n"
        f"version: {version}\n"
        f"{f'source: {source}{chr(10)}' if source else ''}"
        "---\n\n"
        f"{body}\n"
    )
    if existing is not None:
        shutil.copy2(existing, _kept_as(base, filed_as, ".md"))
        target = existing
    else:
        target = base / filed_as / SKILL_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return target, ("updated" if existing is not None else "created")


def delete_skill(name: object, *, workspace: Path | None = None, scope: str = "user") -> Path:
    """Move a skill into `.history/`. Returns where it went."""
    base = base_dir("project" if scope == "project" else "user", workspace)
    path = skill_file(base, str(name or ""))
    if path is None:
        raise SkillRefused(f"no skill '{name}'")
    # With the scripts and other files that came with it.
    folder = path.parent if path.parent != base else None
    kept = _kept_as(
        base, clean_name((folder or path.with_suffix("")).name), "" if folder else ".md"
    )
    shutil.move(folder or path, kept)
    return kept


def _versions(base: Path, name: str) -> list[tuple[str, int, Path]]:
    """The former versions of a skill, each with its second and its number within that."""
    ours = re.compile(re.escape(name) + r"-(\d{8}-\d{6})(?:-(\d+))?(?:\.md)?")
    try:
        found = [(m, p) for p in (base / HISTORY_DIR).iterdir() if (m := ours.fullmatch(p.name))]
    except OSError:
        return []
    return sorted(((m[1], int(m[2] or 1), p) for m, p in found), key=lambda v: v[:2])


def _kept(base: Path, name: str) -> list[Path]:
    """The former versions of a skill, the last one last."""
    return [path for _, _, path in _versions(base, name)]


def restore_skill(name: object) -> Path:
    """Bring back the version of the user's skill that was changed or removed last."""
    base, filed_as = user_skills_dir(), clean_name(name)
    now = skill_file(base, filed_as)
    kept = [p for p in _kept(base, filed_as) if now is None or p.is_file()]
    if not kept:
        raise SkillRefused(f"no earlier version of '{filed_as}' was kept")
    if now is None:
        now = base / filed_as if kept[-1].is_dir() else base / filed_as / SKILL_FILE
        now.parent.mkdir(parents=True, exist_ok=True)
    else:
        # What is there now is kept in turn, in case the older one was the worse.
        shutil.copy2(now, _kept_as(base, filed_as, ".md"))
        now.unlink()
    shutil.move(kept[-1], now)
    return now


def change(name: str, version: int) -> dict:
    """What one write did to a skill of the user (version 0: it was removed), kept with the call
    in the chat like memory.change()."""
    return {"skill": name, "version": version}


def still_holds(done: dict) -> bool:
    """Whether the skill is still as this change left it, and what it was before is there."""
    base, name = user_skills_dir(), clean_name(done.get("skill"))
    path = skill_file(base, name)
    version = read_info(path, name, "user").version if path else 0
    return version == done.get("version") and (version == 1 or bool(_kept(base, name)))


def undo(done: dict) -> None:
    if not still_holds(done):
        raise SkillRefused("that skill has been changed since, so there is nothing to undo here")
    if done.get("version") == 1:
        delete_skill(done.get("skill"))
    else:
        restore_skill(done.get("skill"))
