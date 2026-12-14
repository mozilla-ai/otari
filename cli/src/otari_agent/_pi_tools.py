"""Shared `pi` CLI discovery, semver parsing, and `pi-otari` package inspection."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

from otari_agent._common import SetupError, home_dir

PI_OTARI_PACKAGE = "@mozilla-ai/pi-otari"
PI_OTARI_SOURCE = "npm:@mozilla-ai/pi-otari"
PI_MIN_VERSION = (0, 99, 0)
# The first pi-otari that takes a candidate by its catalog id, such as alibaba/qwen3.6.
PI_OTARI_MIN_VERSION = (0, 9, 0)
# The first pi-otari release whose guardrails enforce correctly.
PI_OTARI_MIN_GUARDRAILS_VERSION = (0, 7, 2)


class PiExtensionInstall(NamedTuple):
    source: str
    version: tuple[int, ...] | None


def pi_dir() -> Path:
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or home_dir() / ".pi" / "agent")


def pi_settings_path() -> Path:
    return pi_dir() / "settings.json"


def parse_semver(text: str) -> tuple[int, ...] | None:
    found = re.search(r"v?(\d+)\.(\d+)\.(\d+)", text.strip())
    return tuple(int(part) for part in found.groups()) if found else None


def read_json_dict(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        raise SetupError(f"{path} is not valid JSON, so it was left alone. Fix it and run this again.") from None
    return loaded if isinstance(loaded, dict) else {}


def write_json_dict(path: Path, document: dict[str, Any]) -> None:
    # pi's settings hold no secrets; writing in place keeps the file's own permissions.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def pi_extension_version(install_dir: Path) -> tuple[int, ...] | None:
    try:
        manifest = json.loads((install_dir / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    version = manifest.get("version") if isinstance(manifest, dict) else None
    return parse_semver(version) if isinstance(version, str) else None


def pi_otari_version() -> tuple[int, ...] | None:
    package = pi_dir() / "npm" / "node_modules" / "@mozilla-ai" / "pi-otari" / "package.json"
    return parse_semver(str(read_json_dict(package).get("version", "")))


def pi_package_listed(extension: str = PI_OTARI_SOURCE) -> bool:
    """Whether pi's settings list this package, as a string or a `{"source": ...}` entry, pinned or not."""
    try:
        packages = read_json_dict(pi_settings_path()).get("packages", [])
    except SetupError:
        return False
    for package in packages if isinstance(packages, list) else []:
        source = package.get("source") if isinstance(package, dict) else package
        if isinstance(source, str) and (source == extension or source.startswith(f"{extension}@")):
            return True
    return False


def pi_user_extension(listing: str) -> PiExtensionInstall | None:
    """The pi-otari entry under `pi list`'s "User packages:" heading, with the version its install directory holds."""
    in_user_section = False
    ours = False
    source: str | None = None
    version: tuple[int, ...] | None = None
    for line in listing.splitlines():
        entry = line.strip()
        if not entry:
            continue
        if not line[0].isspace():
            in_user_section = entry.lower().startswith("user packages")
            ours = False
            continue
        if not in_user_section:
            continue
        if line.startswith("    "):
            if ours and version is None:
                version = pi_extension_version(Path(entry))
            continue
        ours = entry == PI_OTARI_SOURCE or entry.startswith(f"{PI_OTARI_SOURCE}@")
        if ours:
            source = entry
            spec = entry.rsplit("@", 1)[1] if entry != PI_OTARI_SOURCE else ""
            exact = bool(spec) and re.fullmatch(r"v?\d+\.\d+\.\d+", spec) is not None
            version = parse_semver(spec) if exact else None
    return PiExtensionInstall(source, version) if source is not None else None


def run_tool(argv: list[str], *, stdin: str = "", runner: Any = None) -> subprocess.CompletedProcess[str]:
    # An open stdin makes pi wait for input forever, so every tool gets a closed one.
    run_fn = subprocess.run if runner is None else runner
    return run_fn(argv, input=stdin, text=True, capture_output=True, check=False)  # noqa: S603


def tool_error(what: str, done: subprocess.CompletedProcess[str]) -> SetupError:
    detail = (done.stderr or done.stdout or "").strip().splitlines()
    return SetupError(f"{what} failed: {detail[-1] if detail else f'exit {done.returncode}'}")


def pi_version(runner: Any = subprocess.run) -> tuple[int, ...] | None:
    return parse_semver(run_tool(["pi", "--version"], runner=runner).stdout or "")
