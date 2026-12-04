"""CI and the Docker images install the one uv release ``.tool-versions`` names.

Every ``astral-sh/setup-uv`` step reads that file through ``version-file``, and each Dockerfile
copies it in and installs what it names, so changing that one line moves CI and the images
together. ``pyproject.toml``'s ``required-version`` stays a range around it rather than the same
release, because Dependabot runs the uv it bundles and gives up on a ``required-version`` that
refuses it (dependabot/dependabot-core#16847).
"""

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]

_TOOL_VERSIONS = ".tool-versions"

# Each file that installs uv for itself rather than through setup-uv.
_DOCKERFILES = (Path("Dockerfile"), Path("loadtest/uv-tools.Dockerfile"))

_SETUP_UV = "astral-sh/setup-uv@"
_RELEASE = re.compile(r"\d+\.\d+\.\d+")
# Any way a Dockerfile could name a uv version of its own.
_OWN_VERSION = re.compile(r"\bUV_VERSION\b|ghcr\.io/astral-sh/uv:|\buv\s*(?:==|>=|<=|~=|@)\s*\d")


def _pinned_release() -> str:
    """The uv release ``.tool-versions`` names, read the way setup-uv and the Dockerfiles read it."""
    versions = [
        line.split("#", 1)[0].split()[1:]
        for line in (REPO_ROOT / _TOOL_VERSIONS).read_text().splitlines()
        if line.split("#", 1)[0].split()[:1] == ["uv"]
    ]
    assert len(versions) == 1, f"{_TOOL_VERSIONS} should have one uv line, found {len(versions)}"
    assert len(versions[0]) == 1, f"{_TOOL_VERSIONS} should name one uv release, found {versions[0]}"
    return versions[0][0]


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


def test_tool_versions_names_one_exact_release() -> None:
    """A range would let setup-uv install the newest release it admits while an image installs another."""
    release = _pinned_release()
    assert _RELEASE.fullmatch(release), f"{_TOOL_VERSIONS} names uv {release!r}; it should name one release, as X.Y.Z"


def test_required_version_admits_the_pinned_release() -> None:
    """Otherwise uv in CI and in the images refuses every command."""
    spec = _required_version()
    release = _pinned_release()
    assert Version(release) in SpecifierSet(spec), f"required-version {spec!r} refuses uv {release}"


def test_required_version_is_a_range() -> None:
    """An exact required-version refuses the uv Dependabot bundles, and its uv updates stop."""
    spec = _required_version()
    assert not spec.startswith("=="), (
        f"required-version is {spec!r}; keep it a range until dependabot/dependabot-core#16847 ships"
    )


def test_every_setup_uv_step_reads_the_version_from_tool_versions() -> None:
    """Named explicitly, because a step with no version input installs the newest uv."""
    steps = _setup_uv_steps()
    assert steps, "found no astral-sh/setup-uv step, so this test is reading the wrong place"
    for path, step in steps:
        inputs = step.get("with") or {}
        assert "version" not in inputs, f"a setup-uv step in {path} names a uv version of its own"
        version_file = inputs.get("version-file", "")
        # An expression picks the file at run time (the guardrails check falls back for a base
        # commit that predates it), so it has to name the file as its first choice.
        reads = (
            f"/{_TOOL_VERSIONS}' ||" in version_file
            if version_file.startswith("${{")
            else Path(version_file).name == _TOOL_VERSIONS
        )
        assert reads, f"a setup-uv step in {path} should read 'version-file: {_TOOL_VERSIONS}', found {version_file!r}"


def test_every_paths_filter_that_watches_the_lock_watches_tool_versions() -> None:
    """A uv bump is a one-line change to that file, and a workflow that does not watch it never sees one."""
    watched = 0
    for path in sorted((REPO_ROOT / ".github/workflows").glob("*.yml")):
        document = yaml.safe_load(path.read_text())
        # PyYAML reads a bare `on:` key as the boolean True.
        triggers = document.get("on", document.get(True))
        if not isinstance(triggers, dict):
            continue
        for event, config in triggers.items():
            paths = config.get("paths") or [] if isinstance(config, dict) else []
            if "uv.lock" in paths:
                watched += 1
                assert _TOOL_VERSIONS in paths, (
                    f"{path.name} runs on {event} when uv.lock changes but not when {_TOOL_VERSIONS} does"
                )
    assert watched, "found no workflow watching uv.lock, so this test is reading the wrong place"


def test_no_dockerfile_names_a_uv_version_of_its_own() -> None:
    """A version written in a Dockerfile is a second place to change, and the one that gets missed."""
    for path in _DOCKERFILES:
        text = (REPO_ROOT / path).read_text()
        own = [match.group(0) for match in _OWN_VERSION.finditer(text)]
        assert not own, f"{path} names a uv version of its own: {own}"


def test_every_dockerfile_installs_the_release_tool_versions_names() -> None:
    """The file has to be in the image before the step that reads it."""
    for path in _DOCKERFILES:
        lines = (REPO_ROOT / path).read_text().splitlines()
        reads = [n for n, line in enumerate(lines) if not line.startswith("COPY") and f"{_TOOL_VERSIONS})" in line]
        copies = [n for n, line in enumerate(lines) if line.startswith("COPY") and _TOOL_VERSIONS in line]
        assert reads, f"{path} does not install the uv that {_TOOL_VERSIONS} names"
        assert copies and copies[0] < reads[0], f"{path} reads {_TOOL_VERSIONS} before copying it in"


def test_the_load_test_image_builds_from_the_repository_root() -> None:
    """Its Dockerfile copies .tool-versions, which a build context of loadtest/ alone does not hold."""
    compose = yaml.safe_load((REPO_ROOT / "loadtest/docker-compose.yml").read_text())
    build = compose["services"]["tools"]["build"]
    context = (REPO_ROOT / "loadtest" / build["context"]).resolve()
    assert (context / _TOOL_VERSIONS).is_file(), f"the tools image's build context {context} holds no {_TOOL_VERSIONS}"
    assert (context / build["dockerfile"]).resolve() == (REPO_ROOT / "loadtest/uv-tools.Dockerfile").resolve()
