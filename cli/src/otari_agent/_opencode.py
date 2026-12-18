"""OpenCode's OpenAI-compatible provider configuration and launch flags."""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any

from otari_agent._common import API_ROOT, SetupError
from otari_agent._common import snapshot_id as snapshot_id

_MODALITIES = ("text", "image", "audio", "video", "pdf")
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_MAX_INTEGER = 2**53 - 1


def _rates(pricing: dict[str, Any]) -> dict[str, float]:
    return {
        field: value
        for field in ("input", "output", "cache_read", "cache_write")
        if isinstance(value := pricing.get(f"{field}_price_per_million"), (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= _MAX_INTEGER
    }


def _cost(row: dict[str, Any]) -> dict[str, Any] | None:
    pricing = row.get("pricing")
    if (
        not isinstance(pricing, dict)
        or pricing.get("unit") != "token"
        or row.get("pricing_source") in ("none", "dynamic")
    ):
        return None
    rates = _rates(pricing)
    if "input" not in rates or "output" not in rates:
        return None
    # OpenCode has only one context threshold. Other schedules cannot be represented.
    match pricing.get("pricing_tiers", []):
        case [] | None:
            return rates
        case [{"min_input_tokens": 200_000} as tier] if overrides := _rates(tier):
            return {**rates, "context_over_200k": {**rates, **overrides}}
        case _:
            return None


def _metadata(row: dict[str, Any], major: int | None) -> dict[str, Any]:
    model: dict[str, Any] = {}
    context, output = row.get("context_window"), row.get("max_output_tokens")
    if type(context) is int and type(output) is int and 0 < context <= _MAX_INTEGER and 0 < output <= _MAX_INTEGER:
        model["limit"] = {"context": context, "output": min(output, context)}

    if cost := _cost(row):
        model["cost"] = cost

    params = row.get("supported_parameters")
    if isinstance(params, list) and all(isinstance(param, str) for param in params):
        if "tools" in params or "tool_choice" in params:
            model["tool_call"] = True
        if "temperature" in params:
            model["temperature"] = True
        model["reasoning"] = "reasoning" in params

    architecture = row.get("architecture")
    if isinstance(architecture, dict):
        modalities = {}
        for direction in ("input", "output"):
            values = architecture.get(f"{direction}_modalities")
            if isinstance(values, list) and (known := [value for value in _MODALITIES if value in values]):
                modalities[direction] = known
        if "input" in modalities and "output" in modalities:
            model["modalities"] = modalities
        if "input" in modalities:
            model["attachment"] = any(value != "text" for value in modalities["input"])

    reasoning = row.get("reasoning")
    efforts = reasoning.get("supported_efforts") if isinstance(reasoning, dict) else None
    # Without an explicit variants map OpenCode v2 invents low, medium and high.
    model["variants"] = {
        level: {"reasoningEffort": level} for level in _EFFORTS if isinstance(efforts, list) and level in efforts
    }
    if model["variants"] or (isinstance(reasoning, dict) and reasoning.get("default_enabled") is True):
        model["reasoning"] = True
    _adapt_variants(model, major)
    return model


def _adapt_variants(model: dict[str, Any], major: int | None) -> None:
    if model.get("reasoning"):
        # v1 merges defaults into variants. v2 treats "disabled" as an ordinary setting.
        for level in _EFFORTS:
            if major == 1:
                model["variants"].setdefault(level, {"disabled": True})
            elif major is not None and model["variants"].get(level) == {"disabled": True}:
                del model["variants"][level]


def for_launch(text: str, major: int | None) -> str:
    """Adapt a verified snapshot to the installed OpenCode version without changing the saved copy."""
    document = json.loads(text)
    for model in document["provider"]["otari"]["models"].values():
        _adapt_variants(model, major)
    return json.dumps(document, indent=2) + "\n"


def configuration(
    url: str, models: dict[str, dict[str, Any]], preferred: list[str], *, major: int | None = None
) -> str:
    if "{" in url or "}" in url:
        raise SetupError("Use a gateway URL without OpenCode substitutions.")
    ordered = [name for name in preferred if name in models]
    ordered.extend(sorted(models.keys() - set(ordered)))
    if not ordered:
        raise SetupError("No chat models are available to OpenCode on this key. Check your workspace and key access.")
    provider = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Otari",
        "options": {"baseURL": f"{url}{API_ROOT}", "apiKey": "{env:OTARI_API_KEY}"},
        "models": {name: _metadata(models[name], major) for name in ordered},
    }
    document = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"otari/{ordered[0]}",
        "provider": {"otari": provider},
    }
    return json.dumps(document, indent=2) + "\n"


def major_version(binary: str) -> int | None:
    try:
        version = subprocess.run(  # noqa: S603
            [binary, "--version"], capture_output=True, timeout=2, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.match(rb"(?:opencode\s+)?v?([0-9]{1,3})\.", version.stdout.strip())
    return int(match[1]) if version.returncode == 0 and match else None


def launch_args(major: int | None, args: list[str]) -> list[str]:
    """The v2 shared server keeps the config and credentials it first started with."""
    if any(arg.split("=", 1)[0] in ("--standalone", "--server", "--help", "-h", "--version", "-v") for arg in args):
        return args
    if args and args[0] in ("service", "serve", "attach", "upgrade", "update", "uninstall", "auth", "plugin", "reload"):
        return args
    return ["--standalone", *args] if major == 2 else args
