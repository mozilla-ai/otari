"""The rules a file path follows, and what a skill stored under one declares."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import yaml

from gateway.exceptions.files_exceptions import InvalidFilePathError

# Counted in UTF-8 bytes, because the unique index over a tree's paths bounds
# its entries in bytes and refuses a long multibyte path at the commit.
MAX_PATH_BYTES = 1024
_MAX_SEGMENT_LENGTH = 255

# Where a skill sits: ``skills/<name>/SKILL.md``, the Agent Skills layout every
# harness that reads skills already uses.
SKILLS_ROOT = "skills/"
SKILL_FILE = "SKILL.md"
# A SKILL.md is instructions for a model, so one past this is not a skill a
# harness would load whole either.
MAX_SKILL_BYTES = 256 * 1024
# The ``metadata`` key a SKILL.md's row records its front matter under when it
# is written, so listing skills reads no blob.
SKILL_METADATA_KEY = "skill"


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
    if len(path.encode("utf-8", "surrogatepass")) > MAX_PATH_BYTES:
        raise InvalidFilePathError(f"it is longer than {MAX_PATH_BYTES} bytes of UTF-8")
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
    """A skill as a listing shows it.

    ``name`` is the skill's folder, ``skills/<name>/``, which is what loads it
    and what decides whose skill wins between two trees. ``description`` comes
    from the ``SKILL.md`` front matter.
    """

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


def skill_description(text: str | None) -> str:
    """The description a ``SKILL.md``'s front matter declares, or empty when it declares none."""
    if text is None or not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    if end == -1:
        return ""
    try:
        meta = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return ""
    if not isinstance(meta, dict):
        return ""
    return str(meta.get("description") or "").strip()


def skill_metadata(text: str | None) -> dict[str, dict[str, str]]:
    """What a ``SKILL.md``'s row records about it, so a listing need not read its bytes."""
    return {SKILL_METADATA_KEY: {"description": skill_description(text)}}


def recorded_description(metadata: Mapping[str, object] | None) -> str | None:
    """The description a row recorded when its ``SKILL.md`` was written, or None for a row that recorded none."""
    recorded = (metadata or {}).get(SKILL_METADATA_KEY)
    if isinstance(recorded, dict) and isinstance(recorded.get("description"), str):
        return str(recorded["description"])
    return None


def summarize_skill(path: str, text: str | None) -> SkillSummary | None:
    """The skill ``path`` holds and what its ``SKILL.md`` says it does, or None when ``path`` holds no skill.

    A skill without a readable front matter still lists, with no description.
    """
    folder = skill_name_of(path)
    if folder is None:
        return None
    return SkillSummary(name=folder, description=skill_description(text), path=path)
