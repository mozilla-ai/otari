"""Hermes provider setup and chat arguments."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

from otari_agent._common import SetupError
from otari_agent._pi_tools import parse_semver

MIN_VERSION = (0, 22, 5)
_REQUIREMENT = "Install Hermes Agent 0.22.5 or later, then run otari setup --tool hermes."


def _home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")


def _provider() -> Path | None:
    root = _home() / "plugins"
    return next((path for path in (root / "otari", root / "model-providers" / "otari") if path.exists()), None)


def picker_warning() -> str | None:
    """Check the installed manifest without loading or replacing plugin code."""
    provider = _provider()
    if provider is None:
        return None
    version = None
    try:
        for name in ("plugin.yaml", "plugin.yml"):
            path = provider / name
            if path.is_file() and path.stat().st_size <= 65536:
                manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
                raw = manifest.get("version") if isinstance(manifest, dict) else None
                if isinstance(raw, str) and re.fullmatch(r"v?\d+\.\d+\.\d+", raw):
                    version = parse_semver(raw)
                break
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        pass
    if version and version >= (0, 2, 0):
        return None
    reason = "The Otari plugin is outdated." if version else "Could not verify the Otari plugin version."
    return (
        f"{reason} Hermes may show extra models. Filtering needs plugin 0.2.0 or later. "
        "For catalog installs, run hermes plugins update otari when available. Update local copies manually."
    )


def check_enabled() -> None:
    config = _home() / "config.yaml"
    if not config.is_file():
        return
    try:
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return
    plugins = settings.get("plugins") if isinstance(settings, dict) else None
    disabled = plugins.get("disabled") if isinstance(plugins, dict) else None
    if isinstance(disabled, list) and "otari" in disabled:
        raise SetupError("The Otari provider is disabled. Run hermes plugins enable otari to use it.")


def configure(binary: str | None) -> None:
    if not binary:
        raise SetupError(_REQUIREMENT)
    try:
        version = subprocess.run(  # noqa: S603
            [binary, "--version"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SetupError(_REQUIREMENT) from error
    found = parse_semver(f"{version.stdout} {version.stderr}")
    if version.returncode or not found or found < MIN_VERSION:
        raise SetupError(_REQUIREMENT)
    check_enabled()
    if _provider() is not None:
        return
    failure = "Could not install the Otari provider. Run hermes plugins install otari and retry setup."
    env = dict(os.environ)
    env.pop("OTARI_API_KEY", None)
    try:
        # EOF skips the optional prompt to save a key in Hermes's own settings.
        result = subprocess.run(  # noqa: S603
            [binary, "plugins", "install", "otari"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=90,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SetupError(failure) from error
    if result.returncode:
        raise SetupError(failure)


def chat_argv(model: str, arguments: tuple[str, ...]) -> list[str]:
    argv = ["hermes", "chat", "--provider", "otari"]
    flags = arguments[: arguments.index("--")] if "--" in arguments else arguments
    if any(arg.split("=", 1)[0] in ("--provider", "--base-url", "--api-key") for arg in flags):
        raise SetupError("Use hermes chat directly to change the provider, gateway or key.")
    if not any(arg.startswith("-m") or arg.split("=", 1)[0] == "--model" for arg in flags):
        argv.extend(["-m", model])
    return [*argv, *arguments]
