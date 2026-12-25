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
# The family to start on: low-cost open-weight models with several providers. A longer name is a speed,
# price or region tier of the same model.
_START = re.compile(r"deepseek-v4(?:\.(\d+))?-flash(?:-(\d{4}))?", re.IGNORECASE)
# Takes no reasoning setting, and coding tools send one. Kept only where a person chose it.
RETIRED_START = "alibaba/qwen3-coder-30b-a3b-instruct"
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


def _bare(model: str) -> str:
    # A slash separates the model from its provider, a trailing colon can name a variant.
    name = model.rsplit("/", 1)[-1]
    if "/" not in model and not re.fullmatch(r"[^:]+:(?:free|latest|[0-9][^:]*)", name, re.IGNORECASE):
        name = name.split(":", 1)[-1]
    return name.split(":", 1)[0]


def is_coding(model: str) -> bool:
    return _CODING.search(_bare(model)) is not None


def _chats(row: dict[str, Any]) -> bool:
    # The test request and OpenCode call chat completions.
    return row.get("endpoints") != ["/responses"]


def starts_on_own_key(row: dict[str, Any]) -> bool:
    return (
        row.get("own_key") is True
        and (row.get("supported_parameters") is None or "tools" in row["supported_parameters"])
        and _chats(row)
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


def _chosen_by_person(manifest: dict[str, Any], model: str) -> bool:
    return bool(manifest.get("model_picked")) or model in manifest.get("model_preferences", {}).get("added", [])


def saved_start(manifest: dict[str, Any]) -> str | None:
    """The saved model, unless it is one setup chose by itself and no longer starts on."""
    model = manifest.get("model")
    if not isinstance(model, str):
        return None
    return model if _chosen_by_person(manifest, model) or model != RETIRED_START else None


def on_retired_start(manifest: dict[str, Any]) -> bool:
    """Whether setup put the manifest on the retired start and nobody chose it."""
    return manifest.get("model") == RETIRED_START and not _chosen_by_person(manifest, RETIRED_START)


def with_own_start(chat: Catalog, manifest: dict[str, Any], preferences: dict[str, Any]) -> dict[str, Any]:
    """Whoever leaves the retired start gets their own key's model, even one the picker does not call coding."""
    own = own_key_start(chat)
    if own is None or not on_retired_start(manifest):
        return preferences
    return {**preferences, "added": [*preferences.get("added", []), own]}


def _takes(row: dict[str, Any], *parameters: str) -> bool:
    supported = row.get("supported_parameters")
    return supported is None or all(name in supported for name in parameters)


def default_start(chosen: Catalog) -> str | None:
    """The newest of the ``_START`` family, then the first that fits a coding tool, then the first."""
    usable = {name: row for name, row in chosen.items() if _chats(row)} or chosen
    # The snapshot is a month and day, so it only decides where no release date does.
    family = [
        (int(found[1] or 0), str(row.get("release_date") or ""), found[2] or "", name)
        for name, row in usable.items()
        if (found := _START.fullmatch(_bare(name))) and _takes(row, "tools")
    ]
    if family:
        return max(family)[-1]
    fits = (name for name, row in usable.items() if _takes(row, "tools", "reasoning"))
    return next(fits, next(iter(usable), None))


def selection(chat: Catalog, wanted: str | None, preferences: dict[str, Any]) -> Catalog:
    added = set(preferences.get("added", []))
    chosen = {name: row for name, row in chat.items() if preferences.get("all") or name in added or is_coding(name)}
    if wanted not in chosen:
        own = own_key_start(chat)
        wanted = own if own in chosen else default_start(chosen)
    return chosen if wanted is None else {wanted: chosen[wanted], **chosen}
