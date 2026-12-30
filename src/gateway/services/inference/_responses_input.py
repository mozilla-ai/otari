"""Items are recognized only by their gateway id prefix, because OpenAI's own items are legitimately
echoed to OpenAI and must survive.
"""

from __future__ import annotations

from typing import Any

from gateway.log_config import logger
from gateway.services.inference._responses_bridge import REASONING_ITEM_ID_PREFIX
from gateway.services.tools import (
    CODE_INTERPRETER_CALL_ID_PREFIX,
    WEB_SEARCH_CALL_ID_PREFIX,
    ResponsesFileSearchRendering,
)

OMIT_REASONING_EFFORT_HEADER = "Otari-Omit-Reasoning-Effort"


def apply_reasoning_preference(fields: dict[str, Any], omit_effort: str | None) -> None:
    if not omit_effort or omit_effort.strip().lower() != "true":
        return
    _remove_effort(fields)
    if isinstance(extra := fields.get("extra_body"), dict):
        body = extra.copy()
        _remove_effort(body)
        if body:
            fields["extra_body"] = body
        else:
            fields.pop("extra_body")


def _remove_effort(fields: dict[str, Any]) -> None:
    fields.pop("reasoning_effort", None)
    if isinstance(reasoning := fields.get("reasoning"), dict) and "effort" in reasoning:
        if remaining := {key: value for key, value in reasoning.items() if key != "effort"}:
            fields["reasoning"] = remaining
        else:
            fields.pop("reasoning")


def _is_gateway_minted(item: Any, item_type: str, id_prefix: str) -> bool:
    if not isinstance(item, dict) or item.get("type") != item_type:
        return False
    return str(item.get("id") or "").startswith(id_prefix)


def _code_interpreter_call_as_message(item: dict[str, Any]) -> dict[str, Any]:
    """An execution's logs exist nowhere else in the transcript, so dropping the item would make the
    model forget what its code printed.
    """
    code = str(item.get("code") or "")
    parts = [f"[code executed]\n```\n{code}\n```"] if code else ["[code executed]"]
    parts.extend(
        f"logs:\n{output['logs']}"
        for output in item.get("outputs") or []
        if isinstance(output, dict) and output.get("type") == "logs" and output.get("logs")
    )
    if item.get("status") == "failed":
        parts.append("status: failed")
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "\n".join(parts)}]}


def strip_gateway_minted_items(input_data: Any) -> Any:
    """The chat bridge's reasoning item, the gateway's own search items, and any item_reference to
    one are dropped: no upstream stored them, so a native provider would 404.
    """
    if not isinstance(input_data, list):
        return input_data
    kept: list[Any] = []
    touched = 0
    for item in input_data:
        if _is_gateway_minted(item, "code_interpreter_call", CODE_INTERPRETER_CALL_ID_PREFIX):
            kept.append(_code_interpreter_call_as_message(item))
            touched += 1
        elif any(
            _is_gateway_minted(item, kind, prefix) or _is_gateway_minted(item, "item_reference", prefix)
            for kind, prefix in (
                ("web_search_call", WEB_SEARCH_CALL_ID_PREFIX),
                ("code_interpreter_call", CODE_INTERPRETER_CALL_ID_PREFIX),
                ("file_search_call", ResponsesFileSearchRendering.CALL_ID_PREFIX),
                ("reasoning", REASONING_ITEM_ID_PREFIX),
            )
        ):
            touched += 1
        else:
            kept.append(item)
    if touched:
        logger.debug("Rewrote %d gateway-minted output item(s) on the inbound input", touched)
    return kept
