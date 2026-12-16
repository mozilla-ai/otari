"""Hermes provider setup and chat arguments."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

from otari_agent._common import SetupError
from otari_agent._pi_tools import parse_semver

MIN_VERSION = (0, 22, 5)
_REQUIREMENT = "Install Hermes Agent 0.22.5 or later, then run otari setup --tool hermes."


def check_enabled() -> None:
    config = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "config.yaml"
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
    directory = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "plugins"
    # Preserve user-managed versions and local checkouts.
    if (directory / "otari").exists() or (directory / "model-providers" / "otari").exists():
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
