"""The identifier is a digest, so neither the caller's user tag (maybe personal data) nor an Otari
id reaches the provider.
"""

import hashlib
import hmac
import json
from collections.abc import Callable, Mapping
from typing import Any

from any_llm import LLMProvider

from gateway.log_config import logger
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.model_identity import identity_key, infer_vendor
from gateway.types.end_user_field import EndUserField

_DIGEST_VERSION = "otari-upstream-user-v1"

UPSTREAM_USER_FIELD = "_otari_upstream_user"
"""Carries the end-user identifier from the route to each attempt's provider call.

Never a caller field: each format adapter turns it into the field its provider
reads just before the call.
"""

# A provider not named here gets nothing, because an API that does not take user can fail the call.
_USER_FIELD = frozenset(
    {
        LLMProvider.CEREBRAS,
        LLMProvider.DEEPSEEK,
        LLMProvider.FIREWORKS,
        LLMProvider.GROQ,
        LLMProvider.OPENROUTER,
        LLMProvider.XAI,
    }
)
_SAFETY_IDENTIFIER_FIELD = frozenset({LLMProvider.OPENAI, LLMProvider.AZUREOPENAI, LLMProvider.META})
# Azure's v1 API documents safety_identifier with maxLength 64, exactly the digest's length.
_SAFETY_IDENTIFIER_MAX = 64

# Azure's v1 endpoint serves other labs' models on one base URL, and a deployment that does not
# support the field rejects the whole call with a 400.
_MODEL_SCOPED_FIELDS = {LLMProvider.AZUREOPENAI: "OpenAI"}


# Anthropic's API reads ``metadata.user_id`` and rejects ``user``.
_METADATA_USER_ID = frozenset({LLMProvider.ANTHROPIC, LLMProvider.AZUREANTHROPIC, LLMProvider.VERTEXAIANTHROPIC})
# Bedrock's abuse detection reads no end-user id, but requestMetadata reaches the operator's
# invocation logs, which trace abuse reports to a user.
_BEDROCK_METADATA_KEY = "otari_user"
# Gemini's safety_identifier label holds at most 63 characters, one short of the digest, and goes in
# the request body.
_GEMINI_LABEL_KEY = "safety_identifier"
_GEMINI_LABEL_VALUE_MAX = 63


def upstream_user_identifier(workspace_id: str, user_id: str | None, key: str | None, *, tag: str | None = None) -> str:
    """A tag only subdivides its caller's identifier: the user is always digested, so no tag gives
    one user another's identifier.
    """
    parts: list[str | None] = [_DIGEST_VERSION, workspace_id, user_id]
    if tag is not None:
        parts.append(tag)
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    if key is None:
        return hashlib.sha256(payload).hexdigest()
    # codeql[py/weak-sensitive-data-hashing]
    return hmac.new(key.encode(), payload, hashlib.sha256).hexdigest()


class UnidentifiedEndUserError(Exception): ...


def end_user_identifier(
    *,
    key: str | None,
    workspace_id: str | None,
    tag: str | None,
    user_id: str | None,
    session: bool = False,
) -> str:
    """A request with nothing to derive an identifier from raises rather than going upstream
    unscoped, where a block would land on the whole account.
    """
    if session or tag == user_id:
        tag = None
    if not workspace_id or not (tag or user_id):
        raise UnidentifiedEndUserError
    return upstream_user_identifier(workspace_id, user_id, key, tag=tag or None)


END_USER_OVERRIDES_FIELD = "_otari_end_user_field_overrides"
"""Carries the deployment's per-model field choices beside :data:`UPSTREAM_USER_FIELD`."""


def bind_upstream_user(
    request_fields: dict[str, Any], identifier: str | None, *, overrides: Mapping[str, str] | None = None
) -> dict[str, Any]:
    request_fields.pop("user", None)
    request_fields.pop("safety_identifier", None)
    request_fields.pop(UPSTREAM_USER_FIELD, None)
    request_fields.pop(END_USER_OVERRIDES_FIELD, None)
    if identifier is not None:
        request_fields[UPSTREAM_USER_FIELD] = identifier
        if overrides:
            request_fields[END_USER_OVERRIDES_FIELD] = overrides
    return request_fields


def with_upstream_user(
    kwargs: dict[str, Any],
    fields_for: Callable[[dict[str, Any], str, Mapping[str, str] | None], dict[str, Any]],
) -> dict[str, Any]:
    if UPSTREAM_USER_FIELD not in kwargs:
        return kwargs
    out = {key: value for key, value in kwargs.items() if key not in (UPSTREAM_USER_FIELD, END_USER_OVERRIDES_FIELD)}
    out.update(fields_for(out, kwargs[UPSTREAM_USER_FIELD], kwargs.get(END_USER_OVERRIDES_FIELD)))
    return out


def _model_vendor(provider: LLMProvider, model: str) -> str | None:
    catalog = cached_models_dev_catalog()
    entry = catalog.model_for(provider.value, model) if catalog is not None else None
    name = entry.name if entry is not None else None
    canonical = entry.canonical_model_id if entry is not None else None
    key = identity_key(provider.value, model, name)
    return infer_vendor(model, key, canonical)


def _withholds_safety_identifier(provider: LLMProvider, model: str | None) -> bool:
    """An unrecognizable deployment name (operator-chosen, a fine-tune) keeps the provider's field,
    as an OpenAI deployment is what it most likely hides.
    """
    if provider not in _MODEL_SCOPED_FIELDS:
        return False
    if not model:
        return False
    vendor = _model_vendor(provider, model)
    if vendor is None:
        return False
    return vendor != _MODEL_SCOPED_FIELDS[provider]


def end_user_fields(
    provider: LLMProvider | str | None,
    model: str | None,
    identifier: str,
    *,
    overrides: Mapping[str, str] | None = None,
    native_messages: bool = False,
) -> dict[str, Any]:
    """A provider serving other labs' models sends nothing to a deployment known not to be its own,
    which would reject the unknown field.
    """
    try:
        resolved = LLMProvider(provider) if provider is not None else None
    except ValueError:
        return {}
    if resolved is None:
        return {}
    override = _resolve_override(overrides, resolved, model)
    if override is EndUserField.NONE:
        return {}
    if override is EndUserField.USER:
        return {"user": identifier}
    if override is EndUserField.SAFETY_IDENTIFIER:
        return {"safety_identifier": identifier[:_SAFETY_IDENTIFIER_MAX]}
    if native_messages:
        return {"metadata": {"user_id": identifier}}
    if _withholds_safety_identifier(resolved, model):
        logger.debug(
            "no end-user identifier sent to %s:%s: a non-OpenAI deployment on this provider rejects "
            "safety_identifier; set model_end_user_fields: {%r: user} to restore scoping",
            resolved.value,
            model,
            f"{resolved.value}:{model}",
        )
        return {}
    return _provider_chat_fields(resolved, identifier)


def _resolve_override(
    overrides: Mapping[str, str] | None, provider: LLMProvider, model: str | None
) -> EndUserField | None:
    if not overrides or not model:
        return None
    keys = (f"{provider.value}:{model}", f"{provider.value}/{model}", model)
    for key in keys:
        if key in overrides:
            return EndUserField(overrides[key])
    return None


def _provider_chat_fields(resolved: LLMProvider, identifier: str) -> dict[str, Any]:
    if resolved in _USER_FIELD:
        return {"user": identifier}
    if resolved in _SAFETY_IDENTIFIER_FIELD:
        return {"safety_identifier": identifier[:_SAFETY_IDENTIFIER_MAX]}
    if resolved in _METADATA_USER_ID:
        return {"metadata": {"user_id": identifier}}
    if resolved == LLMProvider.BEDROCK:
        return {"requestMetadata": {_BEDROCK_METADATA_KEY: identifier}}
    if resolved == LLMProvider.GEMINI:
        label = {_GEMINI_LABEL_KEY: identifier[:_GEMINI_LABEL_VALUE_MAX]}
        return {"http_options": {"extra_body": {"labels": label}}}
    return {}


def chat_user_fields(
    provider: LLMProvider | str | None,
    identifier: str,
    *,
    model: str | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return end_user_fields(provider, model, identifier, overrides=overrides)


def messages_user_fields(
    provider: LLMProvider | str | None,
    identifier: str,
    *,
    native: bool,
    model: str | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """any-llm serves a non-native model as a chat completion, which drops metadata, so the
    provider's chat field is used instead.
    """
    return end_user_fields(provider, model, identifier, overrides=overrides, native_messages=native)
