"""Build a Codex ``model_catalog_json`` document from selected Otari model rows."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tomllib
from typing import TYPE_CHECKING, Any

from otari_agent._common import SetupError, create_private, state_dir

if TYPE_CHECKING:
    from pathlib import Path

_MAX_INTEGER = 2**53 - 1
_MODALITIES = ("text", "image", "audio")
_EFFORT_DESCRIPTIONS = {
    "none": "No reasoning",
    "minimal": "Minimal reasoning",
    "low": "Fast responses with lighter reasoning",
    "medium": "Balances speed and reasoning depth for everyday tasks",
    "high": "Greater reasoning depth for complex problems",
    "xhigh": "Extra high reasoning depth for complex problems",
    "max": "Maximum reasoning depth for the hardest problems",
    "ultra": "Maximum reasoning with automatic task delegation",
    "persistent": "Keep working on long-running tasks",
}


def _reasoning(row: dict[str, Any], levels: set[str]) -> tuple[list[str], str | None]:
    reasoning = row.get("reasoning")
    if not isinstance(reasoning, dict):
        return [], None
    raw = reasoning.get("supported_efforts")
    efforts: list[str] = []
    if isinstance(raw, list):
        for effort in raw:
            if (
                isinstance(effort, str)
                and effort in levels
                and effort in _EFFORT_DESCRIPTIONS
                and effort not in efforts
            ):
                efforts.append(effort)
    default = reasoning.get("default_effort")
    if not isinstance(default, str) or default not in efforts:
        if reasoning.get("default_enabled") is False and "none" in efforts:
            default = "none"
        elif "medium" in efforts:
            default = "medium"
        elif "low" in efforts:
            default = "low"
        elif efforts:
            default = efforts[0]
        else:
            default = None
    return efforts, default


def _modalities(row: dict[str, Any], inputs: set[str]) -> list[str] | None:
    architecture = row.get("architecture")
    if not isinstance(architecture, dict):
        return None
    raw = architecture.get("input_modalities")
    if not isinstance(raw, list):
        return None
    found = [modality for modality in _MODALITIES if modality in inputs and modality in raw]
    return found or None


def _entry(
    name: str, row: dict[str, Any], priority: int, instructions: str, levels: set[str], inputs: set[str]
) -> dict[str, Any]:
    efforts, default = _reasoning(row, levels)
    entry: dict[str, Any] = {
        "slug": name,
        "display_name": name,
        "description": "Available through Otari.",
        "supported_reasoning_levels": [
            {"effort": effort, "description": _EFFORT_DESCRIPTIONS[effort]} for effort in efforts
        ],
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": True,
        "priority": priority,
        "default_reasoning_summary": "none",
        "support_verbosity": False,
        "supports_reasoning_summaries": False,
        "supports_parallel_tool_calls": False,
        "apply_patch_tool_type": "freeform",
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "experimental_supported_tools": [],
        "base_instructions": instructions,
    }
    if default is not None:
        entry["default_reasoning_level"] = default
    if modalities := _modalities(row, inputs):
        entry["input_modalities"] = modalities
    context = row.get("context_window")
    if type(context) is int and 0 < context <= _MAX_INTEGER:
        entry["context_window"] = context
        entry["max_context_window"] = context
    return entry


class ProbeError(SetupError):
    """The installed Codex could not report its supported model schema."""


def _pin(path: Path, text: str) -> None:
    if not path.exists() and create_private(path, text):
        return
    if path.is_symlink() or not path.is_file() or path.read_text(encoding="utf-8") != text:
        raise SetupError(f"Cannot use the saved Codex launch file at {path}. Move it aside and retry.")


def _chat_only_catalog(models: str) -> str:
    try:
        document = json.loads(models)
        entries = document["models"]
        if not isinstance(entries, list) or not entries or not all(isinstance(entry, dict) for entry in entries):
            raise ValueError
    except (ValueError, KeyError, TypeError) as error:
        raise ProbeError("Could not read the Codex model catalog. Retry to refresh the picker.") from error
    for entry in entries:
        # Bundled hidden models can send additional_tools, freeform exec, and hosted tool_search.
        for field in (
            "use_responses_lite",
            "tool_mode",
            "supports_search_tool",
            "apply_patch_tool_type",
            "default_reasoning_level",
        ):
            entry.pop(field, None)
        entry["supported_reasoning_levels"] = []
    return json.dumps(document) + "\n"


def launch_profile(profile: Path) -> str:
    """Pin the pair while locked so a later refresh cannot change what the child opens."""
    text = profile.read_text(encoding="utf-8")
    chat_only = os.environ.get("OTARI_CODEX_CHAT_ONLY") == "1"
    if chat_only:
        if "model_catalog_json =" not in text:
            raise SetupError("Chat-only mode requires a Codex version with a readable model catalog.")
        # Codex Plan mode supplies an effort independently of the model catalog.
        text += '\n[model_providers.otari.http_headers]\nOtari-Omit-Reasoning-Effort = "true"\n'
        try:
            settings = tomllib.loads(text)
        except tomllib.TOMLDecodeError as error:
            raise SetupError("Could not read the Codex profile. Run otari setup --tool codex.") from error
        if "web_search" not in settings:
            text = 'web_search = "disabled"\n' + text
        elif settings["web_search"] != "disabled":
            raise SetupError(
                "Chat-only mode requires web_search to be disabled. Remove web_search from the Otari profile."
            )
    if "model_catalog_json =" in text:
        path = state_dir() / "codex-models.json"
        reference = f"model_catalog_json = {json.dumps(str(path))}"
        if reference not in text.splitlines():
            raise SetupError("The Codex catalog path changed. Run otari setup --tool codex.")
        models = path.read_text(encoding="utf-8")
        if chat_only:
            models = _chat_only_catalog(models)
        digest = hashlib.sha256(models.encode()).hexdigest()
        catalog_path = state_dir() / "codex-launch" / f"{digest}.json"
        _pin(catalog_path, models)
        text = text.replace(reference, f"model_catalog_json = {json.dumps(str(catalog_path))}", 1)
    name = "otari-" + hashlib.sha256(text.encode()).hexdigest()
    _pin(profile.with_name(f"{name}.config.toml"), text)
    return name


def rebuild(profile: Path, models: dict[str, dict[str, Any]]) -> str | None:
    """Reuse only the verified Codex schema and instructions. The gateway supplies the live selection."""
    path = state_dir() / "codex-models.json"
    settings = tomllib.loads(profile.read_text(encoding="utf-8"))
    if "model_catalog_json" not in settings and settings.get("model") == next(iter(models)):
        return None
    if settings.get("model_catalog_json") != str(path):
        raise ProbeError("Could not read the Codex model catalog. Retry to refresh the picker.")
    return _render(path.read_text(encoding="utf-8"), models, saved=True)


def catalog(binary: str, models: dict[str, dict[str, Any]]) -> str | None:
    """Use the installed CLI's own instructions. Older Codex versions keep their native picker."""
    try:
        result = subprocess.run(  # noqa: S603
            [binary, "debug", "models", "--bundled"], capture_output=True, timeout=3, check=False
        )
        if result.returncode:
            unsupported = (
                rb"(?:unrecognized|unknown|unexpected) (?:subcommand|command|argument|option|flag) "
                rb"[`'\"]?(?:debug|models|--bundled)\b"
            )
            if re.search(unsupported, result.stderr, re.IGNORECASE):
                return None
            raise ProbeError("Could not read the Codex model catalog. Retry to refresh the picker.")
        return _render(result.stdout, models)
    except FileNotFoundError:
        return None
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ProbeError("Could not read the Codex model catalog. Retry to refresh the picker.") from error


def _render(raw: bytes | str, models: dict[str, dict[str, Any]], *, saved: bool = False) -> str:
    try:
        document = json.loads(raw)
        bundled = document["models"]
        primary = next(row for row in bundled if row.get("visibility") == "list" and row.get("base_instructions"))
        instructions = primary["base_instructions"]
        # A single unknown enum value prevents Codex from loading the whole profile.
        levels = {"none", "minimal", "low", "medium", "high", "xhigh"}
        inputs = {"text", "image"}
        if not isinstance(instructions, str):
            raise TypeError
        if saved:
            schema = document.get("otari_schema", {})
            levels.update(schema.get("efforts", []))
            inputs.update(schema.get("inputs", []))
        hidden = []
        for native in bundled:
            if native.get("visibility") == "hide":
                slug = native.get("slug")
                if not isinstance(slug, str) or not slug.strip():
                    raise ValueError
                if slug not in models:
                    hidden.append(native)
            levels.update(item["effort"] for item in native.get("supported_reasoning_levels") or [])
            inputs.update(native.get("input_modalities") or [])
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        StopIteration,
    ) as error:
        raise ProbeError("Could not read the Codex model catalog. Retry to refresh the picker.") from error
    entries = [
        _entry(name, row, index, instructions, levels, inputs)
        for index, (name, row) in enumerate(models.items(), start=1)
    ]
    # Internal Codex tasks (including auto-review) use hidden entries by exact slug.
    entries.extend(hidden)
    # The signed catalog must retain native capabilities even when no selected model uses them.
    schema = {
        "efforts": sorted(levels.intersection(_EFFORT_DESCRIPTIONS)),
        "inputs": sorted(inputs.intersection(_MODALITIES)),
    }
    return json.dumps({"models": entries, "otari_schema": schema}) + "\n"
