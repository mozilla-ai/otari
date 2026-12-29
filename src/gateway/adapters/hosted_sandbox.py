"""What the hosted sandbox adapters (E2B, boxd) share.

Each drives its provider through that provider's SDK, but both resolve a
session's paths against one workspace directory and report a run in the
contract's result block the same way.
"""

import posixpath

from gateway.types.code_execution import ResultBlock


def workspace_path(root: str, path: str) -> str:
    """Resolve ``path`` against the workspace at ``root``, refusing anything that leaves it.

    Paths above the port are always relative, so this is defense in depth for
    the day one is not.
    """
    candidate = posixpath.normpath(posixpath.join(root, path))
    if candidate != root and not candidate.startswith(root + "/"):
        msg = f"path escapes the session workspace: {path!r}"
        raise ValueError(msg)
    return candidate


def result_block(*, stdout: str = "", stderr: str = "", return_code: int = 0) -> ResultBlock:
    """The contract's result block, built from what the provider reported.

    ``content`` stays empty, as it is with the reference backend: which files a
    run produced is worked out above the port, by diffing the workspace.
    """
    return ResultBlock.model_validate(
        {
            "type": "code_execution_tool_result",
            "content": {
                "type": "code_execution_result",
                "stdout": stdout,
                "stderr": stderr,
                "return_code": return_code,
                "content": [],
            },
        }
    )
