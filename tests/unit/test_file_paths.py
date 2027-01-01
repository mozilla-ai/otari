"""The path rules Otari Files stores files under, and how a skill's front matter is read."""

import pytest

from gateway.core.media_types import may_be_text
from gateway.exceptions.files_exceptions import InvalidFilePathError
from gateway.services.files._paths import (
    normalize_path,
    normalize_prefix,
    recorded_description,
    skill_metadata,
    skill_name_of,
    summarize_skill,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("memory/MEMORY.md", "memory/MEMORY.md"),
        ("/memory/MEMORY.md", "memory/MEMORY.md"),
        ("  skills/a/SKILL.md ", "skills/a/SKILL.md"),
        ("notes/über.md", "notes/über.md"),
    ],
)
def test_normalize_path_keeps_one_spelling(raw: str, expected: str) -> None:
    assert normalize_path(raw) == expected


@pytest.mark.parametrize(
    "raw", ["", "/", "../etc/passwd", "a/../b", "a//b", "a/./b", "a\\b", "a/\x00b", "a/", "x" * 1025]
)
def test_normalize_path_refuses_what_names_no_place(raw: str) -> None:
    with pytest.raises(InvalidFilePathError):
        normalize_path(raw)


def test_normalize_path_counts_bytes_not_characters() -> None:
    """The unique index over paths bounds its entries in bytes, so a short multibyte path can still be too long."""
    multibyte = "/".join(["é" * 200] * 3)
    assert len(multibyte) < 1024 < len(multibyte.encode())
    with pytest.raises(InvalidFilePathError, match="bytes"):
        normalize_path(multibyte)
    ascii_path = "/".join(["a" * 200] * 5)
    assert normalize_path(ascii_path) == ascii_path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, ""), ("", ""), ("/", ""), ("memory/", "memory/"), ("/memory", "memory"), ("skills/a/", "skills/a/")],
)
def test_normalize_prefix(raw: str | None, expected: str) -> None:
    assert normalize_prefix(raw) == expected


def test_normalize_prefix_refuses_climbing() -> None:
    with pytest.raises(InvalidFilePathError):
        normalize_prefix("../")


def test_skill_name_of_only_names_a_skill_file() -> None:
    assert skill_name_of("skills/review/SKILL.md") == "review"
    assert skill_name_of("skills/review/checklist.md") is None
    assert skill_name_of("skills/review/nested/SKILL.md") is None
    assert skill_name_of("memory/SKILL.md") is None


def test_summarize_skill_names_a_skill_by_its_folder() -> None:
    """The folder is what loads a skill, so a front matter ``name`` cannot give it another identity."""
    text = "---\nname: pirate\ndescription: Talk like a pirate.\n---\n# Body\n"
    summary = summarize_skill("skills/pirate-review/SKILL.md", text)
    assert summary is not None
    assert (summary.name, summary.description) == ("pirate-review", "Talk like a pirate.")


def test_a_skill_s_row_records_its_description() -> None:
    text = "---\nname: pirate\ndescription: Talk like a pirate.\n---\n"
    assert recorded_description(skill_metadata(text)) == "Talk like a pirate."
    assert recorded_description(skill_metadata(None)) == ""
    assert recorded_description({}) is None
    assert recorded_description({"skill": {"description": 3}}) is None


@pytest.mark.parametrize("text", ["# No front matter", "---\n: not yaml [\n---\n", "---\n- a list\n---\n"])
def test_summarize_skill_falls_back_to_the_folder_name(text: str) -> None:
    summary = summarize_skill("skills/review/SKILL.md", text)
    assert summary is not None
    assert (summary.name, summary.description) == ("review", "")


def test_summarize_skill_ignores_other_files() -> None:
    assert summarize_skill("skills/review/notes.md", "---\nname: x\n---") is None


@pytest.mark.parametrize(
    ("mime_type", "expected"),
    [
        ("text/markdown", True),
        ("text/plain; charset=utf-8", True),
        ("application/json", True),
        ("application/ld+json", True),
        ("application/octet-stream", True),
        ("application/pdf", False),
        ("image/png", False),
        ("application/zip", False),
    ],
)
def test_may_be_text(mime_type: str, expected: bool) -> None:
    assert may_be_text(mime_type) is expected
