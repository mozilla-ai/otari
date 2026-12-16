"""Gateway settings shared by LangChain adapters."""

from __future__ import annotations

import os
from typing import Any

DEFAULT_BASE_URL = "https://api.otari.ai/api/v1"


def gateway_settings(values: dict[str, Any]) -> dict[str, Any]:
    """Resolve Otari credentials before the parent model can read OpenAI defaults."""
    settings = values.copy()
    if not (settings.get("base_url") or settings.get("openai_api_base")):
        settings["base_url"] = os.getenv("OTARI_BASE_URL") or DEFAULT_BASE_URL
    if "api_key" not in settings and "openai_api_key" not in settings:
        settings["api_key"] = os.getenv("OTARI_API_KEY")
    api_key = settings.get("api_key", settings.get("openai_api_key"))
    if not api_key or (isinstance(api_key, str) and not api_key.strip()):
        raise ValueError("Set the `OTARI_API_KEY` environment variable or pass a nonempty `api_key`.")
    return settings
