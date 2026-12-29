"""A derived schema cannot omit a param any-llm understands, which hand-maintained schemas did,
silently dropping params before the provider call.
"""

from typing import Any

from pydantic import BaseModel, Field, create_model

from gateway.core.provider_params import SENSITIVE_PARAM_FIELDS

# any-llm's CompletionParams, ImageGenerationParams and AudioSpeechParams call the model
# ``model_id`` while the gateway takes ``model``.
PARAM_FIELD_RENAMES: dict[str, str] = {"model_id": "model"}

SESSION_LABEL_MAX_LENGTH = 255
SESSION_LABEL_DESC = (
    "Optional caller-supplied label for a run, experiment or conversation, which "
    "names the session the request's trace is grouped under. Stripped before the "
    "request is forwarded upstream to the provider."
)


def derive_request_base(
    params_model: type[BaseModel],
    *,
    base_name: str | None = None,
    rename: dict[str, str] | None = None,
) -> Any:
    rename = PARAM_FIELD_RENAMES if rename is None else rename
    fields: dict[str, Any] = {}
    for field_name, field_info in params_model.model_fields.items():
        if field_name in SENSITIVE_PARAM_FIELDS:
            continue
        target = rename.get(field_name, field_name)
        if field_info.is_required():
            spec: Any = (field_info.annotation, ...)
        elif field_info.default_factory is not None:
            spec = (field_info.annotation, Field(default_factory=field_info.default_factory))
        else:
            spec = (field_info.annotation, field_info.default)
        fields[target] = spec
    return create_model(base_name or f"{params_model.__name__}Base", **fields)
