"""Limits come from an override, then the serving engine, then the live models.dev catalog, then the
pricing snapshot.
"""

import uuid
from typing import TYPE_CHECKING, NamedTuple

from any_llm import AnyLLM
from pydantic import BaseModel, Field

from gateway.core.config import GatewayConfig
from gateway.services.catalog._metadata import metadata_entry
from gateway.services.catalog._model_type import model_type
from gateway.services.catalog._overrides import MetadataOverride, metadata_override
from gateway.services.catalog._served import ServedFacts, served_facts
from gateway.services.model_catalog_service import ModelCatalogEntry
from gateway.services.pricing_service import model_context_window
from gateway.types.models_dev import ModelsDevCatalog

if TYPE_CHECKING:
    from gateway.services.merged_catalog_service import ModelObject


class ModelArchitecture(BaseModel):
    """What a model reads and writes, in OpenRouter's ``architecture`` shape."""

    input_modalities: list[str] = Field(default_factory=list)
    output_modalities: list[str] = Field(default_factory=list)


class ModelReasoning(BaseModel):
    """How a model's reasoning can be set, in OpenRouter's ``reasoning`` shape; a field models.dev omits is unset."""

    supported_efforts: list[str] | None = None
    default_effort: str | None = None
    default_enabled: bool | None = None

    @classmethod
    def from_entry(cls, entry: ModelCatalogEntry) -> "ModelReasoning | None":
        recorded = (entry.reasoning_efforts, entry.reasoning_default_effort, entry.reasoning_default_enabled)
        if not recorded[0] and recorded[1] is None and recorded[2] is None:
            return None
        return cls(
            supported_efforts=list(entry.reasoning_efforts) or None,
            default_effort=entry.reasoning_default_effort,
            default_enabled=entry.reasoning_default_enabled,
        )


class ModelLimits(NamedTuple):
    context_window: int | None
    max_output_tokens: int | None

    @staticmethod
    def of(
        config: GatewayConfig,
        models_dev: ModelsDevCatalog | None,
        model_key: str,
        organization_id: uuid.UUID | None = None,
        *,
        provider_type: str | None = None,
    ) -> "ModelLimits":
        return model_limits(config, models_dev, model_key, organization_id, provider_type=provider_type)


class ModelCapabilities(NamedTuple):
    name: str | None
    supported_parameters: list[str]
    input_modalities: list[str]
    output_modalities: list[str]
    description: str | None = None
    release_date: str | None = None
    knowledge_cutoff: str | None = None
    reasoning: ModelReasoning | None = None


# models.dev lists open-weight models by their Hugging Face ids, which is what vLLM or SGLang report
# as ``root``.
_OPEN_WEIGHTS_PROVIDER = "huggingface"


def _served(config: GatewayConfig, model_key: str, organization_id: uuid.UUID | None) -> ServedFacts | None:
    instance, separator, model_id = model_key.partition(":")
    if not separator:
        return None
    if organization_id is not None and instance not in config.providers:
        own = served_facts(instance, model_id, organization_id)
        if own is not None:
            return own
    return served_facts(instance, model_id)


def _override(config: GatewayConfig, model_key: str, organization_id: uuid.UUID | None) -> MetadataOverride | None:
    instance, separator, model_id = model_key.partition(":")
    if not separator:
        return None
    if organization_id is not None and instance not in config.providers:
        own = metadata_override(instance, model_id, organization_id)
        if own is not None:
            return own
    return metadata_override(instance, model_id)


def _entry(
    config: GatewayConfig,
    models_dev: ModelsDevCatalog | None,
    model_key: str,
    served: ServedFacts | None,
    *,
    provider_type: str | None = None,
) -> ModelCatalogEntry | None:
    instance, separator, model_id = model_key.partition(":")
    if not separator:
        return None
    entry = metadata_entry(models_dev, provider_type or config.provider_instance_type(instance), model_id)
    if entry is not None or served is None:
        return entry
    for name in dict.fromkeys((model_id, served.root)):
        if name and (entry := metadata_entry(models_dev, _OPEN_WEIGHTS_PROVIDER, name)) is not None:
            return entry
    return None


def _sends_response_format(provider_type: str, model_id: str) -> bool:
    """any-llm answers per model (Bedrock takes it only for Claude), whatever models.dev says the
    model can do.
    """
    try:
        provider_class = AnyLLM.get_provider_class(provider_type)
    except Exception:  # noqa: BLE001 - any-llm raises its own types for an unknown provider
        return True
    return provider_class.supports_completion_response_format(model_id)


def model_limits(
    config: GatewayConfig,
    models_dev: ModelsDevCatalog | None,
    model_key: str,
    organization_id: uuid.UUID | None = None,
    *,
    provider_type: str | None = None,
) -> ModelLimits:
    """The pricing snapshot keeps no output limit, and no models.dev output limit may exceed the
    context window the override or engine sets.
    """
    instance, separator, model_id = model_key.partition(":")
    if not separator:
        return ModelLimits(model_context_window(None, model_key), None)
    override = _override(config, model_key, organization_id) or MetadataOverride()
    served = _served(config, model_key, organization_id)
    metadata = _entry(config, models_dev, model_key, served, provider_type=provider_type)
    window = override.context_window or (served.context_window if served else None)
    max_output = metadata.max_output_tokens if metadata else None
    if max_output is not None and window is not None:
        max_output = min(max_output, window)
    return ModelLimits(
        context_window=window
        or (metadata.context_window if metadata else None)
        or model_context_window(instance, model_id),
        max_output_tokens=override.max_output_tokens or max_output,
    )


def served_context_window(provider: str | None, model: str, organization_id: uuid.UUID | None = None) -> int | None:
    override = None
    if provider and organization_id is not None:
        override = metadata_override(provider, model, organization_id)
    if provider and override is None:
        override = metadata_override(provider, model)
    if override is not None and override.context_window is not None:
        return override.context_window
    served = None
    if provider and organization_id is not None:
        served = served_facts(provider, model, organization_id)
    if provider and served is None:
        served = served_facts(provider, model)
    if served is not None and served.context_window is not None:
        return served.context_window
    return model_context_window(provider, model)


def model_capabilities(
    config: GatewayConfig,
    models_dev: ModelsDevCatalog | None,
    model_key: str,
    organization_id: uuid.UUID | None = None,
    *,
    provider_type: str | None = None,
) -> ModelCapabilities | None:
    """An engine's parsers override models.dev: tools need a tool-call parser, and a reasoning
    parser means the model reasons.
    """
    override = _override(config, model_key, organization_id)
    served = _served(config, model_key, organization_id)
    metadata = _entry(config, models_dev, model_key, served, provider_type=provider_type)
    settings = served if served is not None and served.settings_reported else None
    served_modalities = served.input_modalities if served is not None else None
    served_reasoning = served is not None and served.reasoning
    if (
        metadata is None
        and settings is None
        and served_modalities is None
        and not served_reasoning
        and override is None
    ):
        return None
    tool_call = metadata.tool_call if metadata else None
    reasoning = (metadata.reasoning if metadata else None) or served_reasoning
    instance, _, model_id = model_key.partition(":")
    structured_output = metadata.structured_output if metadata else None
    input_modalities = (
        list(served_modalities) if served_modalities else (metadata.input_modalities if metadata else ["text"])
    )
    if settings is not None:
        tool_call = settings.tool_call_parser is not None
        reasoning = reasoning or settings.reasoning_parser is not None
    if override is not None:
        if override.tool_call is not None:
            tool_call = override.tool_call
        if override.reasoning is not None:
            reasoning = override.reasoning
        if override.structured_output is not None:
            structured_output = override.structured_output
        if override.input_modalities is not None:
            input_modalities = list(override.input_modalities)
    if not _sends_response_format(provider_type or config.provider_instance_type(instance), model_id):
        structured_output = False
    flags = (
        (tool_call, ("tools", "tool_choice")),
        (structured_output, ("response_format",)),
        (reasoning, ("reasoning",)),
        (metadata.temperature if metadata else None, ("temperature",)),
    )
    return ModelCapabilities(
        name=metadata.name if metadata else None,
        supported_parameters=[parameter for flag, parameters in flags if flag for parameter in parameters],
        input_modalities=input_modalities,
        output_modalities=metadata.output_modalities if metadata else ["text"],
        description=metadata.description if metadata else None,
        release_date=metadata.release_date if metadata else None,
        knowledge_cutoff=metadata.knowledge_cutoff if metadata else None,
        reasoning=ModelReasoning.from_entry(metadata) if metadata and reasoning else None,
    )


def apply_model_metadata(
    config: GatewayConfig,
    models_dev: ModelsDevCatalog | None,
    obj: "ModelObject",
    metadata_selector: str | None = None,
    *,
    with_name: bool = True,
    organization_id: uuid.UUID | None = None,
    provider_type: str | None = None,
) -> None:
    selector = metadata_selector or obj.id
    limits = model_limits(config, models_dev, selector, organization_id, provider_type=provider_type)
    obj.context_window = limits.context_window
    obj.max_output_tokens = limits.max_output_tokens
    obj.type = model_type(config, models_dev, selector, provider_type=provider_type)
    capabilities = model_capabilities(config, models_dev, selector, organization_id, provider_type=provider_type)
    if capabilities is None:
        obj.name = obj.supported_parameters = obj.architecture = obj.reasoning = None
        obj.description = obj.release_date = obj.knowledge_cutoff = None
        return
    obj.name = capabilities.name if with_name else None
    obj.description = capabilities.description if with_name else None
    obj.release_date = capabilities.release_date if with_name else None
    obj.knowledge_cutoff = capabilities.knowledge_cutoff if with_name else None
    obj.supported_parameters = capabilities.supported_parameters
    obj.reasoning = capabilities.reasoning
    obj.architecture = ModelArchitecture(
        input_modalities=capabilities.input_modalities, output_modalities=capabilities.output_modalities
    )
