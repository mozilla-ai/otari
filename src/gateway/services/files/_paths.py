"""The rules a file path follows, and what a skill stored under one declares."""

from __future__ import annotations

from dataclasses import dataclass

import yaml

from gateway.exceptions.files_exceptions import InvalidFilePathError

MAX_PATH_LENGTH = 1024
_MAX_SEGMENT_LENGTH = 255

# Where a skill sits: ``skills/<name>/SKILL.md``, the Agent Skills layout every
# harness that reads skills already uses.
SKILLS_ROOT = "skills/"
SKILL_FILE = "SKILL.md"
# A SKILL.md is instructions for a model, so one past this is not a skill a
# harness would load whole either.
MAX_SKILL_BYTES = 256 * 1024


def normalize_path(raw: str) -> str:
    """``raw`` as the one spelling a path is stored under.

    Leading slashes are dropped, so ``/notes/a.md`` and ``notes/a.md`` name one
    file. A path that climbs (``..``), repeats a separator or carries a control
    character names nothing.

    Raises:
        InvalidFilePathError: ``raw`` is not a usable path.
    """
    path = raw.strip().lstrip("/")
    if not path:
        raise InvalidFilePathError("it is empty")
    if len(path) > MAX_PATH_LENGTH:
        raise InvalidFilePathError(f"it is longer than {MAX_PATH_LENGTH} characters")
    if "\\" in path or any(not ch.isprintable() for ch in path):
        raise InvalidFilePathError("it holds a backslash or a control character")
    segments = path.split("/")
    for segment in segments:
        if segment in ("", ".", ".."):
            raise InvalidFilePathError("it has an empty, '.' or '..' segment")
        if len(segment) > _MAX_SEGMENT_LENGTH:
            raise InvalidFilePathError(f"a segment is longer than {_MAX_SEGMENT_LENGTH} characters")
    return path


def normalize_prefix(raw: str | None) -> str:
    """A listing prefix, which unlike a path may be empty or end in a separator."""
    if raw is None or not raw.strip().strip("/"):
        return ""
    trailing = raw.rstrip().endswith("/")
    path = normalize_path(raw.rstrip("/"))
    return f"{path}/" if trailing else path


@dataclass(frozen=True)
class SkillSummary:
    """What a skill says about itself in its ``SKILL.md`` front matter."""

    name: str
    description: str
    path: str


def skill_name_of(path: str) -> str | None:
    """The skill a ``skills/<name>/SKILL.md`` path holds, or None for any other path."""
    if not path.startswith(SKILLS_ROOT):
        return None
    parts = path[len(SKILLS_ROOT) :].split("/")
    if len(parts) == 2 and parts[1] == SKILL_FILE:
        return parts[0]
    return None


def summarize_skill(path: str, text: str) -> SkillSummary | None:
    """The name and description a ``SKILL.md`` declares, or None when ``path`` holds no skill.

    The front matter's ``name`` wins over the folder's, and a skill without a
    readable front matter still lists, under its folder name.
    """
    folder = skill_name_of(path)
    if folder is None:
        return None
    name, description = folder, ""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            try:
                meta = yaml.safe_load(text[3:end])
            except yaml.YAMLError:
                meta = None
            if isinstance(meta, dict):
                name = str(meta.get("name") or folder)
                description = str(meta.get("description") or "")
    return SkillSummary(name=name, description=description.strip(), path=path)
