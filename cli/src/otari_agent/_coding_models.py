"""Coding models and personal additions in the order served by the gateway."""

from __future__ import annotations

import re
from typing import Any

# Match model names, including provider-prefixed selectors, but never a provider's name.
_CODING = re.compile(
    r"(?:^|[._-])(?:code|coder|codex|codestral|devstral)(?:$|[._-])"
    r"|^(?:deepseek-v4|glm-5|kimi-k3|minimax-m3)(?:$|[._-])",
    re.IGNORECASE,
)
type Catalog = dict[str, dict[str, Any]]


def chat_models(rows: list[dict[str, Any]]) -> Catalog:
    """IDs reach shell snippets and OpenCode's file and environment expansion."""
    return {
        model: row
        for row in rows
        if isinstance(model := row.get("id"), str)
        and re.fullmatch(r"[a-zA-Z0-9._:/@+][a-zA-Z0-9._:/@+-]*", model)
        and model not in ("__proto__", "constructor", "prototype")
        and not row.get("private_only")
        and row.get("type") in (None, "chat")
    }


def is_coding(model: str) -> bool:
    # A slash separates the model from its provider, a trailing colon can name a variant.
    name = model.rsplit("/", 1)[-1]
    if "/" not in model and not re.fullmatch(r"[^:]+:(?:free|latest|[0-9][^:]*)", name, re.IGNORECASE):
        name = name.split(":", 1)[-1]
    name = name.split(":", 1)[0]
    return _CODING.search(name) is not None


def starts_on_own_key(row: dict[str, Any]) -> bool:
    return (
        row.get("own_key") is True
        and (row.get("supported_parameters") is None or "tools" in row["supported_parameters"])
        # The test request and OpenCode call chat completions.
        and row.get("endpoints") != ["/responses"]
    )


def own_key_start(chat: Catalog) -> str | None:
    """The model to start on that the organization's own provider key pays for: a coding model if it
    serves one, then a priced one, then the newest.
    """
    own = [name for name, row in chat.items() if starts_on_own_key(row)]
    return max(
        own,
        key=lambda name: (
            is_coding(name),
            chat[name].get("pricing") is not None,
            str(chat[name].get("release_date") or ""),
        ),
        default=None,
    )


def selection(chat: Catalog, wanted: str | None, preferences: dict[str, Any]) -> Catalog:
    added = set(preferences.get("added", []))
    chosen = {name: row for name, row in chat.items() if preferences.get("all") or name in added or is_coding(name)}
    if wanted is not None and wanted in chosen:
        return {wanted: chosen[wanted], **chosen}
    return chosen
