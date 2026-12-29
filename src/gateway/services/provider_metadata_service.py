"""Model counts are not computed here since they need a live discovery call the dashboard already
has from GET /v1/models/discoverable.
"""

import os
from dataclasses import dataclass, field
from typing import Literal

from any_llm import AnyLLM, LLMProvider

from gateway.core.config import KEYLESS_SELF_HOSTED_PROVIDERS, GatewayConfig
from gateway.log_config import logger
from gateway.services.pricing import ModelsDevPrice, current_index
from gateway.services.provider_kwargs import AMBIENT_CREDENTIAL_PROVIDERS


@dataclass
class ProviderCapabilities:
    streaming: bool = False
    reasoning: bool = False
    vision: bool = False
    pdf: bool = False
    embeddings: bool = False
    image_generation: bool = False
    audio: bool = False
    rerank: bool = False
    responses_api: bool = False
    moderation: bool = False
    list_models: bool = False


@dataclass
class ProviderInfo:
    instance: str
    provider_type: str
    name: str
    doc_url: str | None = None
    description: str | None = None
    env_key: str | None = None
    pricing_urls: list[str] = field(default_factory=list)
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)
    source: Literal["config"] = "config"


def _any_llm_metadata(provider_type: str) -> object | None:
    try:
        return AnyLLM.get_provider_class(provider_type).get_provider_metadata()
    except Exception as exc:
        logger.debug("no any-llm metadata for provider type %r: %s", provider_type, exc)
        return None


def _models_dev_provider(provider_type: str) -> ModelsDevPrice | None:
    try:
        return current_index().provider_entry(provider_type)
    except Exception as exc:
        logger.debug("models.dev provider lookup failed for %r: %s", provider_type, exc)
        return None


def _capabilities(meta: object | None) -> ProviderCapabilities:
    if meta is None:
        return ProviderCapabilities()

    def flag(name: str) -> bool:
        return bool(getattr(meta, name, False))

    return ProviderCapabilities(
        streaming=flag("streaming"),
        reasoning=flag("reasoning"),
        vision=flag("image"),
        pdf=flag("pdf"),
        embeddings=flag("embedding"),
        image_generation=flag("image_generation"),
        # any-llm splits audio into transcription and speech; the UI shows one Audio badge.
        audio=flag("audio_transcription") or flag("audio_speech"),
        rerank=flag("rerank"),
        responses_api=flag("responses"),
        moderation=flag("moderation"),
        list_models=flag("list_models"),
    )


def _clean(text: str | None) -> str | None:
    """The dataset uses empty strings for absent values."""
    if text is None:
        return None
    stripped = text.strip()
    return stripped or None


def provider_info(config: GatewayConfig, instance: str) -> ProviderInfo:
    provider_type = config.provider_instance_type(instance)
    meta = _any_llm_metadata(provider_type)
    gp = _models_dev_provider(provider_type)

    # Prefer models.dev's display name (OpenAI) over any-llm's lowercase type name; fall back to the
    # instance key.
    name = _clean(getattr(gp, "provider_name", None)) or _clean(getattr(meta, "name", None)) or instance

    return ProviderInfo(
        instance=instance,
        provider_type=provider_type,
        name=name,
        doc_url=_clean(getattr(meta, "doc_url", None)),
        description=None,
        env_key=_clean(getattr(meta, "env_key", None)),
        pricing_urls=[doc] if (doc := _clean(getattr(gp, "provider_doc", None))) else [],
        capabilities=_capabilities(meta),
    )


def list_provider_info(config: GatewayConfig) -> list[ProviderInfo]:
    return sorted((provider_info(config, instance) for instance in config.providers), key=lambda info: info.instance)


@dataclass
class KnownProvider:
    id: str
    name: str
    env_key: str | None = None
    default_api_base: str | None = None
    requires_api_key: bool = True
    # True lets the add-provider form treat a pasted key as optional; always False when there is no
    # env_key.
    env_key_present: bool = False


@dataclass
class KnownProviderSummary:
    id: str
    name: str


def list_known_provider_summaries() -> list[KnownProviderSummary]:
    """Lightweight so the picker does not lag: ids come from the any-llm registry and names from
    models.dev, so no provider SDK is imported.
    """
    summaries = [
        KnownProviderSummary(id=pid, name=_clean(getattr(_models_dev_provider(pid), "provider_name", None)) or pid)
        for pid in AnyLLM.get_supported_providers()
    ]
    return sorted(summaries, key=lambda summary: summary.name.lower())


def known_provider_detail(provider_id: str) -> KnownProvider | None:
    """Imports only the selected provider's module; None when the id is unknown or an optional
    dependency is missing, which the route maps to 404.
    """
    try:
        pid = LLMProvider.from_string(provider_id).value
    except Exception:
        return None
    try:
        cls = AnyLLM.get_provider_class(pid)
        meta = cls.get_provider_metadata()
    except Exception as exc:
        logger.debug("no provider detail for %r: %s", pid, exc)
        return None
    gp = _models_dev_provider(pid)
    name = _clean(getattr(gp, "provider_name", None)) or _clean(getattr(meta, "name", None)) or pid
    raw_env = _clean(getattr(meta, "env_key", None))
    # any-llm uses the literal string "None" for keyless backends (Ollama, llama.cpp).
    env_key = None if raw_env in (None, "None") else raw_env
    return KnownProvider(
        id=pid,
        name=name,
        env_key=env_key,
        default_api_base=_clean(getattr(cls, "API_BASE", None)),
        # Not whether any-llm names a variable: keyless and ambient-credential providers declare one
        # they never insist on.
        requires_api_key=env_key is not None
        and pid not in KEYLESS_SELF_HOSTED_PROVIDERS
        and pid not in AMBIENT_CREDENTIAL_PROVIDERS,
        env_key_present=env_key is not None and bool((os.getenv(env_key) or "").strip()),
    )
