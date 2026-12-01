"""The uv version is written once, in ``pyproject.toml``, and everything that installs uv reads it there.

``required-version`` names one exact release. Every ``astral-sh/setup-uv`` step reads it through
``version-file``, and each Dockerfile copies the file in and installs what it requires, so changing
that one line moves CI, the images and a contributor's uv together. Exact rather than a range,
because ``setup-uv`` installs the newest release a range admits, which an image pinned inside the
same range need not be.
"""

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Each file that installs uv for itself rather than through setup-uv.
_DOCKERFILES = (Path("Dockerfile"), Path("loadtest/uv-tools.Dockerfile"))

_SETUP_UV = "astral-sh/setup-uv@"
_EXACT = re.compile(r"==\d+\.\d+\.\d+")
# Any way a Dockerfile could name a uv version of its own.
_OWN_VERSION = re.compile(r"\bUV_VERSION\b|ghcr\.io/astral-sh/uv:|\buv\s*(?:==|>=|<=|~=|@)")


def _required_version() -> str:
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    spec = manifest["tool"]["uv"]["required-version"]
    assert isinstance(spec, str)
    return spec


def _setup_uv_steps() -> list[tuple[Path, dict[str, Any]]]:
    """Every setup-uv step in a workflow or a composite action, with the file it is in."""
    found: list[tuple[Path, dict[str, Any]]] = []
    github = REPO_ROOT / ".github"
    for path in sorted([*github.glob("workflows/*.yml"), *github.glob("actions/*/action.yml")]):
        document = yaml.safe_load(path.read_text())
        jobs = document.get("jobs") or {"runs": document.get("runs") or {}}
        found.extend(
            (path.relative_to(REPO_ROOT), step)
            for job in jobs.values()
            for step in job.get("steps") or []
            if str(step.get("uses", "")).startswith(_SETUP_UV)
        )
    return found


def test_required_version_is_one_exact_release() -> None:
    """A range lets setup-uv and a Docker image each pick a different release inside it."""
    spec = _required_version()
    assert _EXACT.fullmatch(spec), f"required-version is {spec!r}; it should name one release, as '==X.Y.Z'"


def test_every_setup_uv_step_reads_the_version_from_pyproject() -> None:
    """Named explicitly, because a step whose workspace root holds no pyproject.toml otherwise installs the latest."""
    steps = _setup_uv_steps()
    assert steps, "found no astral-sh/setup-uv step, so this test is reading the wrong place"
    for path, step in steps:
        inputs = step.get("with") or {}
        assert "version" not in inputs, f"a setup-uv step in {path} names a uv version of its own"
        version_file = inputs.get("version-file", "")
        assert Path(version_file).name == "pyproject.toml", (
            f"a setup-uv step in {path} should read 'version-file: pyproject.toml', found {version_file!r}"
        )


def test_no_dockerfile_names_a_uv_version_of_its_own() -> None:
    """A version written in a Dockerfile is a second place to change, and the one that gets missed."""
    for path in _DOCKERFILES:
        text = (REPO_ROOT / path).read_text()
        own = [match.group(0) for match in _OWN_VERSION.finditer(text)]
        assert not own, f"{path} names a uv version of its own: {own}"


def test_every_dockerfile_installs_the_version_pyproject_requires() -> None:
    """The file has to be in the image before the step that reads it."""
    for path in _DOCKERFILES:
        lines = (REPO_ROOT / path).read_text().splitlines()
        reads = [n for n, line in enumerate(lines) if '["required-version"]' in line]
        copies = [n for n, line in enumerate(lines) if line.startswith("COPY") and "pyproject.toml" in line]
        assert reads, f"{path} does not install the uv that pyproject.toml's required-version names"
        assert copies and copies[0] < reads[0], f"{path} reads pyproject.toml before copying it in"


def test_the_load_test_image_builds_from_the_repository_root() -> None:
    """Its Dockerfile copies pyproject.toml, which a build context of loadtest/ alone does not hold."""
    compose = yaml.safe_load((REPO_ROOT / "loadtest/docker-compose.yml").read_text())
    build = compose["services"]["tools"]["build"]
    context = (REPO_ROOT / "loadtest" / build["context"]).resolve()
    assert (context / "pyproject.toml").is_file(), f"the tools image's build context {context} holds no pyproject.toml"
    assert (context / build["dockerfile"]).resolve() == (REPO_ROOT / "loadtest/uv-tools.Dockerfile").resolve()
