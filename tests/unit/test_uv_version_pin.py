"""Every place that installs uv installs the floor of ``required-version``.

A mismatch fails here rather than in a Docker build or a load test.
"""

import importlib.util
import re
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

_DOCKERFILES = (Path("Dockerfile"), Path("loadtest/uv-tools.Dockerfile"))

_SETUP_UV = "astral-sh/setup-uv@"
_REQUIRED_VERSION = re.compile(r"^required-version\s*=", re.MULTILINE)
_RANGE = re.compile(r">=(?P<floor>\d+\.\d+\.\d+),<(?P<ceiling>\d+\.\d+(?:\.\d+)?)")
_ARG = re.compile(r"^ARG UV_VERSION=(\S+)\s*$", re.MULTILINE)
_UV_IMAGE = re.compile(r"ghcr\.io/astral-sh/uv:(\S+)")
# Ways to install uv other than copying it from the published image.
_OTHER_INSTALL = re.compile(r"pip3? install[^\n]*\buv\b|astral\.sh/uv|pipx install[^\n]*\buv\b|uv self update")


def _required_version() -> str:
    spec = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["uv"]["required-version"]
    assert isinstance(spec, str)
    return spec


def _floor() -> str:
    match = _RANGE.fullmatch(_required_version())
    assert match, f"required-version is {_required_version()!r}; expected the form '>=X.Y.Z,<A.B.C'"
    return match.group("floor")


def _setup_uv_steps() -> list[tuple[Path, dict[str, Any]]]:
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


def _check_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_uv_version", REPO_ROOT / "scripts/check_uv_version.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_required_version_is_declared_once() -> None:
    found = _REQUIRED_VERSION.findall((REPO_ROOT / "pyproject.toml").read_text())
    assert len(found) == 1, f"expected one required-version declaration, found {len(found)}"


def test_required_version_is_a_range_whose_floor_is_an_exact_release() -> None:
    _floor()


def test_required_version_is_not_an_exact_pin() -> None:
    """Dependabot runs the uv it bundles and stops updating a lock whose required-version refuses it."""
    assert not _required_version().startswith("=="), (
        "keep required-version a range until dependabot/dependabot-core#16847 ships"
    )


def test_every_setup_uv_step_installs_the_floor() -> None:
    """Without ``resolution-strategy: lowest`` setup-uv installs the newest release the range admits."""
    steps = _setup_uv_steps()
    assert steps, "found no astral-sh/setup-uv step, so this test is reading the wrong place"
    for path, step in steps:
        inputs = step.get("with") or {}
        assert "version" not in inputs, f"a setup-uv step in {path} names a uv version of its own"
        assert Path(inputs.get("version-file", "")).name == "pyproject.toml", (
            f"a setup-uv step in {path} should read 'version-file: pyproject.toml'"
        )
        assert inputs.get("resolution-strategy") == "lowest", (
            f"a setup-uv step in {path} should set 'resolution-strategy: lowest'"
        )


def test_every_dockerfile_pins_the_floor() -> None:
    """``COPY --from`` cannot read pyproject.toml, so each Dockerfile mirrors the floor in a build argument."""
    floor = _floor()
    for path in _DOCKERFILES:
        pinned = _ARG.findall((REPO_ROOT / path).read_text())
        assert pinned == [floor], f"{path} should declare one 'ARG UV_VERSION={floor}', found {pinned}"


def test_no_dockerfile_installs_uv_another_way() -> None:
    for path in _DOCKERFILES:
        text = (REPO_ROOT / path).read_text()
        tags = _UV_IMAGE.findall(text)
        assert tags == ["${UV_VERSION}"], f"{path} should take uv only from ghcr.io/astral-sh/uv:${{UV_VERSION}}"
        other = [match.group(0) for match in _OTHER_INSTALL.finditer(text)]
        assert not other, f"{path} installs uv another way: {other}"


def test_the_local_check_reads_the_same_floor() -> None:
    assert _check_script().pinned_release() == _floor()


def test_contributing_names_the_floor() -> None:
    assert f"`uv` {_floor()}," in (REPO_ROOT / "CONTRIBUTING.md").read_text(), (
        f"CONTRIBUTING.md's prerequisites should name uv {_floor()}"
    )
