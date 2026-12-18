"""Otari's Chat Completions headers and usage extensions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any
from urllib.parse import quote

from langchain_core.outputs import ChatGeneration
from pydantic import AfterValidator, Field, TypeAdapter

_MAX_TAGS = 16


def _spend_tags(tags: dict[str, str]) -> dict[str, str]:
    if "session_id" in tags:
        raise ValueError("Otari reserves session_id for trace grouping. Set conversation_id instead.")
    return tags


ConversationId = Annotated[str, Field(strict=True, max_length=512, pattern=r"^[!-~]([ -~]*[!-~])?$")]
Tags = Annotated[
    dict[
        Annotated[str, Field(strict=True, min_length=1, max_length=64)],
        Annotated[str, Field(strict=True, max_length=512)],
    ],
    Field(max_length=_MAX_TAGS),
    AfterValidator(_spend_tags),
]
_conversation = TypeAdapter(ConversationId)
_tags = TypeAdapter(Tags)


def _check_tag_count(tags: dict[str, str], payload: dict[str, Any]) -> None:
    # The OpenAI client overlays extra_body at the top level before sending the request.
    extra = payload.get("extra_body") or {}
    metadata = extra.get("metadata", payload.get("metadata"))
    if not isinstance(metadata, Mapping):
        return
    keys = set(tags)
    keys.update(k for k, v in metadata.items() if k != "spend_logs_metadata" and v is not None)
    nested = metadata.get("spend_logs_metadata")
    if isinstance(nested, Mapping):
        keys.update(k for k, v in nested.items() if v is not None)
    if len(keys) > _MAX_TAGS:
        raise ValueError(f"otari_tags and request metadata allow at most {_MAX_TAGS} distinct tags combined.")


def request_headers(
    conversation_id: str | None, tags: dict[str, str] | None, payload: dict[str, Any]
) -> dict[str, str]:
    headers = {}
    if conversation_id is not None:
        headers["Otari-Conversation-Id"] = _conversation.validate_python(conversation_id)
    if tags is not None:
        pairs = _tags.validate_python(tags)
        if pairs:
            _check_tag_count(pairs, payload)
            headers["Otari-Tags"] = ",".join(f"{quote(k, safe='')}={quote(v, safe='')}" for k, v in pairs.items())
    return headers


def record_headers(generation: ChatGeneration, *, keep_headers: bool) -> None:
    info = generation.generation_info or {}
    message = generation.message.response_metadata
    headers = info.get("headers") or message.get("headers") or {}
    if not headers:
        return
    if not keep_headers:
        info.pop("headers", None)
        message.pop("headers", None)
    normalized = {key.lower(): value for key, value in headers.items()}
    otari: dict[str, Any] = {}
    for field in ("provider", "model", "request_id"):
        if value := normalized.get("otari-" + field.replace("_", "-")):
            otari[field] = value
    attempts = normalized.get("otari-attempt-count", "")
    if attempts.isascii() and attempts.isdigit() and len(attempts) <= 9:
        otari["attempt_count"] = int(attempts)
    fallback = normalized.get("otari-fallback", "").lower()
    if fallback in ("true", "false"):
        otari["fallback"] = fallback == "true"
    if otari:
        message.setdefault("otari", {}).update(otari)


def record_cost(generation: ChatGeneration, usage: dict[str, Any] | None) -> None:
    if usage:
        for field in ("cost_usd", "tool_cost_usd", "pricing_source"):
            if isinstance(usage.get(field), str):
                generation.message.response_metadata.setdefault("otari", {})[field] = usage[field]
