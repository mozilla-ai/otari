"""The directories this machine lets an agent work in. A client names a project by id; its path is
read here and never leaves the runner.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from otari_agent._common import state_dir

_PROJECT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ProjectError(Exception):
    pass


@dataclass(frozen=True)
class Project:
    id: str
    path: Path


def config_path() -> Path:
    return state_dir() / "remote.yml"


def load_projects(path: Path | None = None) -> dict[str, Project]:
    """Each path is resolved once, symlinks included, so the agent starts in the directory the
    configuration meant at load time, whatever the link points to later.
    """
    path = path or config_path()
    if not path.is_file():
        return {}
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ProjectError(f"{path} is not valid YAML") from exc
    entries = document.get("projects") if isinstance(document, dict) else None
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise ProjectError(f"{path}: 'projects' maps a project id to a directory")
    projects: dict[str, Project] = {}
    for project_id, directory in entries.items():
        if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
            raise ProjectError(f"{path}: project id {project_id!r} is not letters, digits, '_' or '-'")
        if not isinstance(directory, str) or not directory:
            raise ProjectError(f"{path}: project {project_id} names no directory")
        try:
            resolved = Path(directory).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ProjectError(f"{path}: project {project_id}: {directory} does not exist") from exc
        if not resolved.is_dir():
            raise ProjectError(f"{path}: project {project_id}: {directory} is not a directory")
        projects[project_id] = Project(project_id, resolved)
    return projects


def _entries(path: Path) -> tuple[dict[str, object], dict[str, object]]:
    document: object = {}
    if path.is_file():
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ProjectError(f"{path} is not valid YAML") from exc
    if not isinstance(document, dict):
        raise ProjectError(f"{path} is not a mapping")
    entries = document.setdefault("projects", {})
    if not isinstance(entries, dict):
        raise ProjectError(f"{path}: 'projects' maps a project id to a directory")
    return document, entries


def add_project(project_id: str, directory: Path, path: Path | None = None) -> Project:
    """Rewriting the file drops its comments; every other entry and key is kept."""
    path = path or config_path()
    if not _PROJECT_ID.fullmatch(project_id):
        raise ProjectError(f"project id {project_id!r} is not letters, digits, '_' or '-'")
    resolved = directory.expanduser().resolve()
    if not resolved.is_dir():
        raise ProjectError(f"{directory} is not a directory")
    document, entries = _entries(path)
    entries[project_id] = str(resolved)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return Project(project_id, resolved)


def remove_project(project_id: str, path: Path | None = None) -> bool:
    path = path or config_path()
    if not path.is_file():
        return False
    document, entries = _entries(path)
    if entries.pop(project_id, None) is None:
        return False
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return True
