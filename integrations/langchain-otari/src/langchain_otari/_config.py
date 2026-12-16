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
    if not (settings.get("api_key") or settings.get("openai_api_key")):
        api_key = os.getenv("OTARI_API_KEY")
        if not api_key:
            raise ValueError("Set the `OTARI_API_KEY` environment variable or pass `api_key`.")
        settings["api_key"] = api_key
    return settings
