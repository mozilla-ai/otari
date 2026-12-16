import re
from collections.abc import Mapping
from typing import Any

from gateway.ports.billing_port import InvocationFacts
from gateway.services.traces import Dialect, read_turn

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
# A field named file_path in a coding agent's tool schema is not a file sent.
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
    values = [value] if isinstance(value, str) else value if isinstance(value, list | tuple) else []
    return set().union(*(_media_in(item) for item in values if isinstance(item, str)))


def _media(value: Any, *, content: bool) -> set[str]:
    """Among settings, a non-JSON value is a transport object (timeout, client) and declares
    nothing.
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
    return isinstance(value, list | tuple) and any(
        isinstance(item, Mapping) and item.get("type") == "item_reference" for item in value
    )


def continues_tool_call(fields: Mapping[str, Any], dialect: Dialect | None) -> bool:
    """The dialect is the endpoint's, never guessed: a Chat body may carry an extra input that never
    reaches the provider.
    """
    if dialect is None:
        return False
    items = fields.get("input" if dialect == "responses" else "messages")
    newest = _newest_input(items, skip_system=dialect != "responses")
    if newest is None or not read_turn(dialect, items).answered:
        return False
    if dialect == "responses":
        return isinstance(newest.get("call_id"), str) and "output" in newest
    if dialect == "chat":
        return isinstance(newest.get("tool_call_id"), str) and "content" in newest
    return True


def _newest_input(items: Any, *, skip_system: bool) -> Mapping[str, Any] | None:
    """The turn parser drops malformed items, which would expose an older one as the newest."""
    if not isinstance(items, list | tuple):
        return None
    for item in reversed(items):
        if not isinstance(item, Mapping):
            return None
        if not (skip_system and item.get("role") == "system"):
            return item
    return None


class InvocationClassifier:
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
        # Content stored at the provider, such as a stored conversation or prompt, is invisible to
        # the gateway.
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
        dialect: Dialect | None = None,
    ) -> InvocationFacts:
        kinds = cls.input_kinds(fields)
        settings = {key: value for key, value in fields.items() if key not in _CONTENT_FIELDS}
        output = frozenset({"text"} | _media(settings, content=False))
        return InvocationFacts(
            operation=operation,
            input_kinds=kinds,
            output_modalities=output,
            complete="unknown" not in kinds,
            choices=choices,
            declares_tools=declares_tools,
            continues_tool_call=continues_tool_call(fields, dialect),
        )
