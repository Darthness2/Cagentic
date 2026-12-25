"""Canonical, allow-listed workspace browsing and selection."""

from __future__ import annotations

import os
from pathlib import Path


class WorkspaceError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def in_words(folder: Path) -> str:
    """The folder as it stands in a sentence. A home folder is named after its owner, so its name
    alone reads as a person."""
    if folder == Path.home().resolve():
        return "your home folder"
    return f"the folder \u201c{folder.name or folder}\u201d"


def at_start(config: dict, home: Path) -> tuple[Path, str]:
    """The folder the app starts in, and what to tell the person when it isn't the one they chose.

    A folder on a drive that isn't plugged in is still their choice: it stays saved, and is used
    again once it is back.
    """
    gateway = config.get("gateway")
    chosen = gateway.get("workspace") if isinstance(gateway, dict) else None
    if not isinstance(chosen, str) or not chosen:
        return home, ""
    try:
        return WorkspacePolicy.from_config(config, Path(chosen)).validate(chosen), ""
    except WorkspaceError:
        return home, (
            f"The folder Cagentic works in can't be opened: {chosen}. "
            "It works in your home folder until that one is back."
        )


class WorkspacePolicy:
    def __init__(self, roots: list[str | Path], *, fixed: bool = False):
        self.fixed = fixed  # somebody wrote down which folders are allowed, so none is added
        unique: dict[str, Path] = {}
        for raw in roots:
            try:
                root = Path(raw).expanduser().resolve(strict=True)
            except (OSError, RuntimeError, TypeError, ValueError):
                continue
            if root.is_dir() and os.access(root, os.R_OK | os.X_OK):
                unique[str(root)] = root
        self.roots = list(unique.values())

    @classmethod
    def from_config(cls, config: dict, initial: Path) -> "WorkspacePolicy":
        env = os.environ.get("CAGENTIC_WORKSPACE_ROOTS")
        raw_gateway = config.get("gateway")
        gateway = raw_gateway if isinstance(raw_gateway, dict) else {}
        configured = gateway.get("workspace_roots")
        if env is not None:
            roots: list[str | Path] = [p for p in env.split(os.pathsep) if p]
        elif configured:
            roots = configured if isinstance(configured, list) else [configured]
        else:
            roots = [initial, Path.home() / "Projects", Path.home() / "Developer"]
            if gateway.get("workspace"):
                # What the app works in until a folder is picked. Chats that belong to a folder in
                # there go on opening after one was.
                roots.append(Path.home())
        return cls(roots, fixed=env is not None or bool(configured))

    def validate(self, raw: object) -> Path:
        path = self._resolve(raw)
        if not any(_within(path, root) for root in self.roots):
            raise WorkspaceError("path is outside the allowed workspace roots", 403)
        return self._folder(path)

    def allow(self, raw: object) -> Path:
        """Take in a folder that was picked in the system's own folder window.

        Only for that: the window shows that a person at this computer chose it, which a path that
        came over HTTP doesn't. Folders that were written down as the limit stay the limit.
        """
        path = self._folder(self._resolve(raw))
        if not any(_within(path, root) for root in self.roots):
            if self.fixed:
                raise WorkspaceError("path is outside the allowed workspace roots", 403)
            self.roots.append(path)
        return path

    @staticmethod
    def _resolve(raw: object) -> Path:
        if not isinstance(raw, str) or not raw or "\x00" in raw:
            raise WorkspaceError("path must be a non-empty absolute path")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            raise WorkspaceError("path must be absolute")
        if ".." in candidate.parts:
            raise WorkspaceError("path traversal is not allowed")
        try:
            return candidate.resolve(strict=True)
        except FileNotFoundError:
            raise WorkspaceError("path does not exist", 404)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"invalid or inaccessible path: {exc}")

    @staticmethod
    def _folder(path: Path) -> Path:
        if not path.is_dir():
            raise WorkspaceError("path is not a directory")
        if not os.access(path, os.R_OK | os.X_OK):
            raise WorkspaceError("path is not readable", 403)
        return path

    def browse(self, raw: str) -> dict:
        if raw == "":
            return {
                "path": "",
                "folders": [{"name": p.name or str(p), "path": str(p)} for p in self.roots],
            }
        path = self.validate(raw)
        folders: dict[str, dict] = {}
        try:
            children = list(path.iterdir())
        except PermissionError:
            raise WorkspaceError("path is not readable", 403)
        except OSError as exc:
            raise WorkspaceError(f"could not browse path: {exc}")
        for child in children:
            try:
                canonical = child.resolve(strict=True)
                if not child.is_dir() or not any(_within(canonical, r) for r in self.roots):
                    continue
                if not os.access(canonical, os.R_OK | os.X_OK):
                    continue
            except (OSError, RuntimeError):
                continue
            folders[str(canonical)] = {"name": child.name, "path": str(canonical)}
        result = {
            "path": str(path),
            "parent": str(path.parent),
            "folders": sorted(
                folders.values(),
                key=lambda item: (item["name"].casefold(), item["name"]),
            ),
        }
        return result
