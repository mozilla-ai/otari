"""Fail when the installed uv is not the release this repository pins.

The pin is the floor of ``[tool.uv] required-version`` in ``pyproject.toml``. uv
itself refuses a version outside that range, but any release inside it can still
rewrite the lock, so this holds a contributor to the floor exactly, as CI and the
Docker images are. Standard library only.
"""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_FLOOR = re.compile(r">=\s*(\d+\.\d+\.\d+)\s*(?:,|$)")
_INSTALLED = re.compile(r"^uv (\d+\.\d+\.\d+)\b")


def pinned_release(pyproject: Path = REPO_ROOT / "pyproject.toml") -> str:
    """The floor of ``required-version``, which is the release CI and the images install."""
    spec = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["uv"]["required-version"]
    match = _FLOOR.search(spec)
    if not match:
        raise SystemExit(f"required-version {spec!r} has no '>=X.Y.Z' floor to read the pinned uv from")
    return match.group(1)


def installed_release() -> str:
    # `uv run` names its own binary in UV, which is the uv that would rewrite the lock.
    output = subprocess.run(
        [os.environ.get("UV", "uv"), "--version"], capture_output=True, text=True, check=True
    ).stdout
    match = _INSTALLED.match(output)
    if not match:
        raise SystemExit(f"could not read a uv version from {output.strip()!r}")
    return match.group(1)


def main() -> int:
    pinned, installed = pinned_release(), installed_release()
    if installed == pinned:
        return 0
    print(
        f"uv {installed} is installed, but this repository pins uv {pinned}"
        " (the floor of required-version in pyproject.toml).\n"
        f"Run: uv self update {pinned}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
