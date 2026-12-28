"""Default is False (extract): a wrong native verdict silently drops the block, and local providers'
any-llm flags over-report (Ollama drops PDFs).
"""

from __future__ import annotations

from dataclasses import dataclass

from any_llm import AnyLLM, LLMProvider

from gateway.core.config import GatewayConfig
from gateway.log_config import logger

# any-llm sets these capability flags on a shared base class so they over-report; native passthrough
# must be opted into per model.
_LOCAL_PROVIDERS: frozenset[LLMProvider] = frozenset(
    {
        LLMProvider.OLLAMA,
        LLMProvider.VLLM,
        LLMProvider.LLAMACPP,
        LLMProvider.LMSTUDIO,
    }
)

_MODEL_EXCEPTIONS: dict[tuple[LLMProvider, str], tuple[bool, bool]] = {
    # Seen live: deepseek-v4-pro accepts an image and answers as if none came.
    (LLMProvider.DEEPSEEK, "deepseek-v4-pro"): (False, False),
    # Mistral 5 accepts images under both names for each model, despite the provider-wide flag.
    (LLMProvider.MISTRAL, "mistral-5-flash"): (True, False),
    (LLMProvider.MISTRAL, "mistral-5-0-flash"): (True, False),
    (LLMProvider.MISTRAL, "mistral-5-nano"): (True, False),
    (LLMProvider.MISTRAL, "mistral-5-0-nano"): (True, False),
}


@dataclass(frozen=True)
class Capabilities:
    image: bool
    pdf: bool
    source: str  # "config" | "model_exception" | "provider_metadata" | "default"


def resolve_capabilities(
    config: GatewayConfig,
    provider: LLMProvider,
    model: str,
    instance: str | None = None,
) -> Capabilities:
    """instance lets an operator key overrides on the same instance:model selector requests use."""
    # Both provider:model and provider/model are accepted; the instance-scoped key is most specific
    # and the bare model key the final fallback.
    keys: list[str] = []
    if instance is not None and instance != provider.value:
        keys.extend((f"{instance}:{model}", f"{instance}/{model}"))
    keys.extend((f"{provider.value}:{model}", f"{provider.value}/{model}", model))
    for key in keys:
        override = config.model_capabilities.get(key)
        if override is not None:
            return Capabilities(override.supports_image, override.supports_pdf, "config")

    exception = _MODEL_EXCEPTIONS.get((provider, model))
    if exception is not None:
        return Capabilities(*exception, "model_exception")

    if provider not in _LOCAL_PROVIDERS:
        try:
            meta = AnyLLM.get_provider_class(provider).get_provider_metadata()
            return Capabilities(meta.image, meta.pdf, "provider_metadata")
        except Exception as exc:  # noqa: BLE001 - metadata lookup is best-effort
            logger.debug("provider metadata lookup failed for %s: %s", provider.value, exc)

    return Capabilities(image=False, pdf=False, source="default")
