"""The files domain: uploaded files, their lifecycle, and the sweep that gives their storage back."""

from gateway.services.files._paths import SkillSummary
from gateway.services.files._sandbox_bridge import SandboxFileBridge
from gateway.services.files._service import (
    FileBackends,
    FileContent,
    FileDialect,
    FileListing,
    FilePage,
    FileScope,
    FileService,
    FileTreePage,
    NewFile,
    NewOutput,
    SkillDocument,
    SweepBatch,
)
from gateway.services.files._staging import StagedFile
from gateway.services.files._sweeper import run_file_sweeper
from gateway.services.files._tree_access import FileTreeAccess

__all__ = [
    "FileBackends",
    "FileContent",
    "FileDialect",
    "FileListing",
    "FilePage",
    "FileScope",
    "FileService",
    "NewFile",
    "NewOutput",
    "SandboxFileBridge",
    "FileTreeAccess",
    "FileTreePage",
    "SkillDocument",
    "SkillSummary",
    "StagedFile",
    "SweepBatch",
    "run_file_sweeper",
]
