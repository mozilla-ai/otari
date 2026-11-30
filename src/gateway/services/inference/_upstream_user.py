"""The end-user identifier a provider call carries, and the field each provider reads it from.

A provider that enforces its usage policy per end user needs an identifier per
end user, or a block meant for one person lands on the whole upstream account.
The identifier is a digest, so neither the caller's user tag (which may be
personal data) nor an Otari id reaches the provider.
"""

import hashlib
import hmac
import json
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any

from any_llm import LLMProvider

from gateway.log_config import logger
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.model_identity import identity_key, infer_vendor

_DIGEST_VERSION = "otari-upstream-user-v1"

UPSTREAM_USER_FIELD = "_otari_upstream_user"
"""Carries the end-user identifier from the route to each attempt's provider call.

Never a caller field: each format adapter turns it into the field its provider
reads just before the call.
"""

# Chat APIs that document ``user`` as an end-user id for abuse monitoring. any-llm
# sends DeepSeek's as DeepSeek's own ``user_id``. A provider not named in this module
# gets nothing, because an API that does not take ``user`` can fail the call.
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
# Chat APIs that document ``safety_identifier`` and deprecate ``user``.
_SAFETY_IDENTIFIER_FIELD = frozenset({LLMProvider.OPENAI, LLMProvider.AZUREOPENAI, LLMProvider.META})
# Azure's OpenAI v1 API documents ``safety_identifier`` with ``maxLength: 64`` on its
# chat and Responses bodies: exactly the digest's length, with no room to spare.
_SAFETY_IDENTIFIER_MAX = 64

# The one provider whose ``safety_identifier`` decision is per model rather than
# per provider. Its v1 endpoint serves OpenAI's models and other labs' models on
# one base URL, one credential and one request shape (Microsoft's api-version
# lifecycle guide shows a DeepSeek deployment through the plain OpenAI client),
# and a deployment that does not support a field rejects the whole call with a
# 400 rather than ignoring it.
_MODEL_SCOPED_FIELDS = {LLMProvider.AZUREOPENAI: "OpenAI"}


class EndUserField(str, Enum):
    """The end-user field a model's deployment is known to accept.

    ``DEFAULT`` applies no override: the provider's own field, and nothing where
    a provider serves another lab's model. ``NONE`` withholds the identifier.
    """

    DEFAULT = "default"
    NONE = "none"
    SAFETY_IDENTIFIER = "safety_identifier"
    USER = "user"


# Anthropic's API reads ``metadata.user_id`` and rejects ``user``.
_METADATA_USER_ID = frozenset({LLMProvider.ANTHROPIC, LLMProvider.AZUREANTHROPIC, LLMProvider.VERTEXAIANTHROPIC})
# Bedrock's abuse detection reads no end-user id, but ``requestMetadata`` reaches the
# operator's invocation logs, which is where an AWS abuse report's prompt ids are
# traced back to a user.
_BEDROCK_METADATA_KEY = "otari_user"
# The Gemini API reads an aggregator's end-user id from the ``safety_identifier``
# label, whose value is at most 63 characters: one short of the digest. google-genai
# refuses a ``labels`` config field outside Vertex AI, so it goes in the request body.
# Vertex AI documents the same ``labels`` for billing only, so it is left out.
_GEMINI_LABEL_KEY = "safety_identifier"
_GEMINI_LABEL_VALUE_MAX = 63


def upstream_user_identifier(workspace_id: str, user_id: str | None, key: str | None, *, tag: str | None = None) -> str:
    """The identifier for ``user_id`` within ``workspace_id``, or for a ``tag`` of that user's own.

    A tag only subdivides its caller's identifier: the user is always digested, so
    no tag gives one user another's identifier, and a digest with a tag never
    equals one without. Keyed with ``key`` when one is set, so the same user is
    not linkable across deployments; an unkeyed digest otherwise.
    """
    parts: list[str | None] = [_DIGEST_VERSION, workspace_id, user_id]
    if tag is not None:
        parts.append(tag)
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    if key is None:
        return hashlib.sha256(payload).hexdigest()
    # codeql[py/weak-sensitive-data-hashing]
    return hmac.new(key.encode(), payload, hashlib.sha256).hexdigest()


class UnidentifiedEndUserError(Exception):
    """There is no workspace, or neither a user tag nor a user, to derive the identifier from."""


def end_user_identifier(
    *,
    key: str | None,
    workspace_id: str | None,
    tag: str | None,
    user_id: str | None,
    session: bool = False,
) -> str:
    """The identifier a request's provider calls carry.

    The caller's own user tag tells apart the end users behind the resolved user,
    except on a dashboard ``session``, which names no end user; a tag equal to the
    resolved user is no tag. A request with nothing to derive it from raises
    :class:`UnidentifiedEndUserError` rather than going upstream unscoped, where a
    block would land on the whole account.
    """
    if session or tag == user_id:
        tag = None
    if not workspace_id or not (tag or user_id):
        raise UnidentifiedEndUserError
    return upstream_user_identifier(workspace_id, user_id, key, tag=tag or None)


_FIELD_OVERRIDES = "_otari_end_user_field_overrides"
"""Carries the deployment's per-model field choices beside :data:`UPSTREAM_USER_FIELD`."""


def bind_upstream_user(
    request_fields: dict[str, Any], identifier: str | None, *, overrides: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Replace the caller's ``user`` and ``safety_identifier`` with ``identifier``, in place."""
    request_fields.pop("user", None)
    request_fields.pop("safety_identifier", None)
    request_fields.pop(UPSTREAM_USER_FIELD, None)
    request_fields.pop(_FIELD_OVERRIDES, None)
    if identifier is not None:
        request_fields[UPSTREAM_USER_FIELD] = identifier
        if overrides:
            request_fields[_FIELD_OVERRIDES] = overrides
    return request_fields


def with_upstream_user(
    kwargs: dict[str, Any],
    fields_for: Callable[[dict[str, Any], str, Mapping[str, str] | None], dict[str, Any]],
) -> dict[str, Any]:
    """A copy of ``kwargs`` with the carried identifier in the fields ``fields_for`` names for this call."""
    if UPSTREAM_USER_FIELD not in kwargs:
        return kwargs
    out = {key: value for key, value in kwargs.items() if key not in (UPSTREAM_USER_FIELD, _FIELD_OVERRIDES)}
    out.update(fields_for(out, kwargs[UPSTREAM_USER_FIELD], kwargs.get(_FIELD_OVERRIDES)))
    return out


def _model_vendor(provider: LLMProvider, model: str) -> str | None:
    """The lab behind ``model``, or None where nothing names one.

    models.dev's canonical id first, then the id's own org segment, then the
    model family, as the catalog reads it. A custom deployment name answers
    None, which is the case the caller must not guess about.
    """
    catalog = cached_models_dev_catalog()
    entry = catalog.model_for(provider.value, model) if catalog is not None else None
    name = entry.name if entry is not None else None
    canonical = entry.canonical_model_id if entry is not None else None
    key = identity_key(provider.value, model, name)
    return infer_vendor(model, key, canonical)


def _withholds_safety_identifier(provider: LLMProvider, model: str | None) -> bool:
    """Whether ``safety_identifier`` would be rejected as unknown by this model's deployment.

    True only where a vendor other than the provider's own is positively named.
    An unrecognizable deployment (an operator-chosen name, a fine-tune) keeps the
    provider's field, because that is today's behavior and an OpenAI deployment
    is what such a name most likely hides.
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
    """The keyword arguments that carry ``identifier`` to ``provider/model``.

    The operator's ``model_end_user_fields`` entry wins, matched on
    ``provider:model``, ``provider/model``, then the bare model. Without one,
    the provider's own field applies, except that a provider which serves other
    labs' models sends nothing to a deployment known not to be its own: such a
    deployment rejects the unknown field instead of ignoring it.

    ``native_messages`` selects a model's own Messages API, whose field is
    ``metadata.user_id``; the operator's override still wins there.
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
            "no end-user identifier sent to %s:%s: a non-OpenAI deployment on this provider "
            "rejects safety_identifier; set model_end_user_fields to restore scoping",
            resolved.value,
            model,
        )
        return {}
    return _provider_chat_fields(resolved, identifier)


def _resolve_override(
    overrides: Mapping[str, str] | None, provider: LLMProvider, model: str | None
) -> EndUserField | None:
    """The operator's declared field for this model, most specific key first."""
    if not overrides or not model:
        return None
    keys = (f"{provider.value}:{model}", f"{provider.value}/{model}", model)
    for key in keys:
        if key in overrides:
            return EndUserField(overrides[key])
    return None


def _provider_chat_fields(resolved: LLMProvider, identifier: str) -> dict[str, Any]:
    """The field ``resolved``'s own chat API reads."""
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
    """The chat-completion keyword arguments that carry ``identifier`` to ``provider/model``."""
    return end_user_fields(provider, model, identifier, overrides=overrides)


def messages_user_fields(
    provider: LLMProvider | str | None,
    identifier: str,
    *,
    native: bool,
    model: str | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The Messages keyword arguments that carry ``identifier`` to ``provider``.

    ``native`` says the call's model is served by a Messages API of its own.
    any-llm serves any other as a chat completion, where it drops ``metadata``
    and forwards extra keyword arguments to that call, so the provider's chat
    field is used instead.
    """
    return end_user_fields(provider, model, identifier, overrides=overrides, native_messages=native)
