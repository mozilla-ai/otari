"""Modality facts from the effective provider request, found by looking for media.

Nothing here names a provider, a tool or a block type. A request is text unless
something in it declares media: a ``type`` naming one (``image_url``,
``input_audio``, ``document``, ``image_generation``), a MIME type that is not
text, a field named for one (``file_id``, ``audio``, ``image_config``), or a
modality list (``modalities``, ``response_modalities``) asking for one. So a tool
record or an option a provider adds later counts as text until it carries media.
"""

import re
from collections.abc import Mapping
from typing import Any

from gateway.ports.billing_port import InvocationFacts
from gateway.services.traces import read_turn

# Words that declare media, wherever they appear in a type or a field name.
_MEDIA_WORDS = {
    "image": "image",
    "audio": "audio",
    "speech": "audio",
    "voice": "audio",
    "video": "video",
    "file": "file",
    "document": "file",
    "upload": "file",
    "pdf": "file",
}
_CONTENT_FIELDS = ("messages", "input", "input_data", "prompt", "system", "instructions")
# Payloads that describe text rather than carry content: a tool's arguments and
# schema, a structured-output schema, citations, caller labels, the HTTP client.
# A field named ``file_path`` in a coding agent's tool schema is not a file sent.
_OPAQUE_FIELDS = frozenset(
    {
        "arguments",
        "input",
        "parameters",
        "input_schema",
        "schema",
        "json_schema",
        "citations",
        "annotations",
        "metadata",
        "http_client",
    }
)
_TEXT_MIME = ("text/", "application/json", "application/xml")


def _words(name: str) -> set[str]:
    """``response_modalities`` -> ``{"response", "modality"}``, singular."""
    words = set()
    for word in re.split(r"[^a-z]+", name.lower()):
        if word.endswith("ies"):
            word = word[:-3] + "y"
        elif word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word:
            words.add(word)
    return words


def _media_in(name: str) -> set[str]:
    return {_MEDIA_WORDS[word] for word in _words(name) if word in _MEDIA_WORDS}


def _mime_kind(value: Mapping[str, Any]) -> str | None:
    """The kind a block's own MIME type, or its ``source``'s, names; ``None`` where it names none."""
    source = value.get("source")
    for holder in (value, source if isinstance(source, Mapping) else {}):
        for key in ("media_type", "mime_type", "mimeType"):
            mime = holder.get(key)
            if isinstance(mime, str) and mime:
                if mime.lower().startswith(_TEXT_MIME):
                    return "text"
                major = mime.split("/", 1)[0].lower()
                return major if major in {"image", "audio", "video"} else "file"
    return None


def _requested(value: Any) -> set[str]:
    """The media a modality list asks for: ``["TEXT", "IMAGE"]`` -> ``{"image"}``."""
    values = [value] if isinstance(value, str) else value if isinstance(value, list | tuple) else []
    return set().union(*(_media_in(item) for item in values if isinstance(item, str)))


def _media(value: Any, *, content: bool) -> set[str]:
    """The media ``value`` declares at any depth.

    In ``content``, a value that is not JSON-shaped is ``"unknown"``: the gateway
    cannot tell what it carries. Among settings such a value is a transport
    object (a timeout, a client) and declares nothing.
    """
    if value is None or isinstance(value, str | int | float | bool):
        return set()
    if isinstance(value, list | tuple):
        return set().union(*(_media(item, content=content) for item in value))
    if not isinstance(value, Mapping):
        return {"unknown"} if content else set()
    found: set[str] = set()
    mime = _mime_kind(value)
    if mime is not None:
        # A text document is text whatever its block is called.
        found |= {mime} - {"text"}
    elif isinstance(value.get("type"), str):
        found |= _media_in(value["type"])
    for key, child in value.items():
        if key == "type" or key in _OPAQUE_FIELDS or not isinstance(key, str):
            continue
        words = _words(key)
        if "modality" in words:
            found |= _requested(child)
            continue
        if child not in (None, False, "", [], {}):
            found |= {_MEDIA_WORDS[word] for word in words if word in _MEDIA_WORDS}
        found |= _media(child, content=content)
    return found


def _references_stored_item(value: Any) -> bool:
    """Whether a Responses ``input`` holds an ``item_reference``, which names an item the provider stored."""
    return isinstance(value, list | tuple) and any(
        isinstance(item, Mapping) and item.get("type") == "item_reference" for item in value
    )


def continues_tool_call(fields: Mapping[str, Any]) -> bool:
    """Whether the newest input is the result of a tool call the model made, whichever dialect carries it.

    Read by the parser the traces use for an agent loop, so a request is a continuation here exactly when
    it is one there: Chat ends on a ``tool`` message, Messages on a user turn holding a ``tool_result``
    block (under any trailing system message), Responses on a ``function_call_output`` or
    ``custom_tool_call_output`` item. An earlier result in the history is a conversation that has moved on.
    """
    if (items := fields.get("input")) is not None:
        return _ends_on_mapping(items) and bool(read_turn("responses", items).answered)
    messages = fields.get("messages")
    return _ends_on_mapping(messages) and bool(
        read_turn("chat", messages).answered or read_turn("messages", messages).answered
    )


def _ends_on_mapping(items: Any) -> bool:
    """Whether the last raw item is an object: the turn parser drops malformed ones, which would expose an older one."""
    return isinstance(items, list | tuple) and bool(items) and isinstance(items[-1], Mapping)


class InvocationClassifier:
    """Classify protocol structures without interpreting prompt text or fetching URLs."""

    @staticmethod
    def input_kinds(fields: Mapping[str, Any]) -> frozenset[str]:
        content = [fields.get(key) for key in _CONTENT_FIELDS]
        extra_body = fields.get("extra_body")
        if isinstance(extra_body, Mapping):
            # A raw-body override (Codex's restored ``input``) replaces what is sent.
            content += [extra_body.get(key) for key in _CONTENT_FIELDS]
        kinds = set().union(*(_media(value, content=True) for value in content))
        if any(value is not None for value in content):
            kinds.add("text")
        # Content stored at the provider, which the gateway cannot see: a stored conversation, or a stored prompt.
        prompt = fields.get("prompt")
        if (
            fields.get("previous_response_id")
            or fields.get("conversation")
            or (isinstance(prompt, Mapping) and prompt.get("id"))
            or _references_stored_item(fields.get("input"))
        ):
            kinds.add("unknown")
        if fields.get("container"):
            kinds.add("file")
        return frozenset(kinds)

    @classmethod
    def classify(
        cls,
        fields: Mapping[str, Any],
        *,
        operation: str,
        choices: int = 1,
        declares_tools: bool = False,
    ) -> InvocationFacts:
        """The facts of the request body ``fields``, which arrived on ``operation``.

        ``declares_tools`` is the caller's own answer, since a tool may be declared in a header as well as a field.
        """
        kinds = cls.input_kinds(fields)
        settings = {key: value for key, value in fields.items() if key not in _CONTENT_FIELDS}
        # Any setting, tool or pass-through option that names a medium asks for it:
        # ``modalities``, ``audio``, ``response_modalities``, ``speech_config``,
        # a provider's ``image_generation`` tool.
        output = frozenset({"text"} | _media(settings, content=False))
        return InvocationFacts(
            operation=operation,
            input_kinds=kinds,
            output_modalities=output,
            complete="unknown" not in kinds,
            choices=choices,
            declares_tools=declares_tools,
            continues_tool_call=continues_tool_call(fields),
        )
