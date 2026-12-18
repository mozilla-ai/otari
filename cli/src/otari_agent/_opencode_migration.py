"""Read-only checks for OpenCode plugins that overlap Otari's generated provider."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from otari_agent import _opencode
from otari_agent._common import home_dir

_MAX_SIZE = 2**20
# Keep quoted strings intact, including URLs and escaped quotes inside JSONC.
_STRING = r'"(?:[^"\\]|\\.)*"'
# Match a stray opener at the same offset so an unterminated token fails on its first scan.
_COMMENT = re.compile(_STRING + r'|//[^\r\n]*|/\*.*?\*/|/\*|"', re.DOTALL)
_TRAILING_COMMA = re.compile(_STRING + r"|,(?=\s*[}\]])")


def _keep_string(match: re.Match[str]) -> str:
    if match[0] in ('"', "/*"):
        raise ValueError("Unterminated JSONC token")
    return match[0] if match[0].startswith('"') else " "


def _config(text: str) -> dict[str, Any]:
    if len(text) > _MAX_SIZE:
        return {}
    try:
        cleaned = _COMMENT.sub(_keep_string, text)
        data = json.loads(_TRAILING_COMMA.sub(_keep_string, cleaned))
    except (ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _configs(roots: list[Path]) -> Iterator[dict[str, Any]]:
    for root in roots:
        for name in ("config.json", "opencode.json", "opencode.jsonc"):
            path = root / name
            try:
                if path.is_file() and path.stat().st_size <= _MAX_SIZE:
                    yield _config(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
    yield _config(os.environ.get("OPENCODE_CONFIG_CONTENT", ""))


def _discovery_plugin(entries: object) -> bool:
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, list) and entry:
                entry = entry[0]
            elif isinstance(entry, dict):
                entry = entry.get("package")
            if isinstance(entry, str) and entry.removeprefix("npm:").split("@", 1)[0] == "opencode-models-discovery":
                return True
    return False


def _enabled(config: dict[str, Any], provider: str, options: str) -> bool | None:
    node: Any = config
    for field in (provider, "otari", options, "modelsDiscovery", "enabled"):
        if not isinstance(node, dict):
            return None
        node = node.get(field)
    return node if isinstance(node, bool) else None


def picker_warnings(major: int | None = None, *, binary: str | None = None) -> Iterator[str]:
    """Report likely conflicts without running plugins or expanding config references."""
    roots = [Path(os.environ.get("XDG_CONFIG_HOME") or home_dir() / ".config") / "opencode"]
    if custom := os.environ.get("OPENCODE_CONFIG_DIR"):
        roots.append(Path(custom))
    legacy = modern = False
    legacy_enabled = modern_enabled = None
    for config in _configs(roots):
        legacy |= _discovery_plugin(config.get("plugin"))
        modern |= _discovery_plugin(config.get("plugins"))
        if (value := _enabled(config, "provider", "options")) is not None:
            legacy_enabled = value
        if (value := _enabled(config, "providers", "settings")) is not None:
            modern_enabled = value

    if (legacy or modern) and binary and major is None:
        major = _opencode.major_version(binary)

    # v1 discovers OpenAI-compatible providers by default. v2 requires an explicit opt-in.
    default = os.environ.get("OPENCODE_MODELS_DISCOVERY_DEFAULT_ENABLED", "").strip().lower()
    implicit = legacy and major != 2 and default not in {"false", "0", "no", "off"}
    # OpenCode 2 can also read a legacy provider when no modern override exists.
    enabled = legacy_enabled if major == 1 or modern_enabled is None else modern_enabled
    installed = legacy or (modern and major != 1)
    if installed and (enabled if enabled is not None else implicit):
        yield (
            "opencode-models-discovery may add extra Otari models. Set modelsDiscovery.enabled to false "
            "for Otari only in your OpenCode settings."
        )
    for root in roots:
        for folder in ("plugins", "plugin"):
            try:
                present = (root / folder / "otari-metadata.js").is_file()
            except OSError:
                continue
            if present:
                yield (
                    "Otari now supplies prices and limits. Review otari-metadata.js and move it out of "
                    "OpenCode's plugin directory if it duplicates those settings."
                )
                return
