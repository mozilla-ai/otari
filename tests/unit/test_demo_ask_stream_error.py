"""The demo ask scripts, run against stub ``curl`` and ``docker`` commands."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = [pytest.param("web-search", id="web-search"), pytest.param("code-exec", id="code-exec")]

# The pause puts the headers after the start of the Python process that reads the reply.
_CURL = """#!/bin/sh
path=
previous=
for argument in "$@"; do
  [ "$previous" = "-D" ] && path="$argument"
  previous="$argument"
done
case "$*" in
  *chat/completions*)
    sleep 1.5
    [ -n "$path" ] && printf 'HTTP/1.1 401 Unauthorized\\r\\n' > "$path"
    printf '{"detail": "the key was refused"}'
    ;;
esac
exit 0
"""

_DOCKER = """#!/bin/sh
echo "no such container" >&2
exit 1
"""

_DOCKER_WITHOUT_LOGS = """#!/bin/sh
[ "$1" = logs ] && exit 1
echo container-id
"""


def _run(tmp_path: Path, demo: str, docker: str = _DOCKER) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("curl", _CURL), ("docker", docker)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return subprocess.run(
        ["/bin/bash", str(_REPO_ROOT / "demo" / demo / "ask.sh"), "a question"],
        cwd=tmp_path,
        env={"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "OTARI_URL": "http://127.0.0.1:1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("demo", _SCRIPTS)
def test_an_error_that_arrives_late_is_reported(tmp_path: Path, demo: str) -> None:
    result = _run(tmp_path, demo)

    assert result.returncode == 2, result.stdout + result.stderr
    assert "the key was refused" in result.stdout
    assert "syntax error" not in result.stderr


@pytest.mark.parametrize("demo", _SCRIPTS)
def test_unreadable_container_logs_do_not_stop_the_question(tmp_path: Path, demo: str) -> None:
    result = _run(tmp_path, demo, docker=_DOCKER_WITHOUT_LOGS)

    assert "the key was refused" in result.stdout, result.stdout + result.stderr
