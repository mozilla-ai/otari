from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import PurePosixPath
from typing import Self

# Stamped on a sandbox-produced file so a listing can tell a run's artifact from a user's upload.
CODE_EXECUTION_OUTPUT_PURPOSE = "code_execution_output"


@dataclass(frozen=True)
class StagedFile:
    """Carries the storage ref rather than the bytes, so a large upload is read once, when the
    sandbox opens.
    """

    file_id: str
    filename: str
    mime_type: str
    storage_ref: str
    # Carried so a copy made elsewhere can be given a life no longer than the one Otari gives the
    # file.
    expires_at: datetime | None = None

    def named_for_sandbox(self, taken: Collection[str]) -> Self:
        return replace(self, filename=_unique_name(self.filename, taken))


def _unique_name(filename: str, taken: Collection[str]) -> str:
    """A name is reduced to its last path segment so separators neither nest nor escape, and
    suffixed ``-2``, ``-3`` on collision.
    """
    base = PurePosixPath(filename.replace("\\", "/")).name
    if base in ("", ".", ".."):
        base = "file"
    if base not in taken:
        return base
    stem, dot, ext = base.rpartition(".")
    if not dot or not stem:
        stem, ext = base, ""
    else:
        ext = f".{ext}"
    n = 2
    while f"{stem}-{n}{ext}" in taken:
        n += 1
    return f"{stem}-{n}{ext}"
