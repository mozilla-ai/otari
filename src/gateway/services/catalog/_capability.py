"""any-llm refuses a call its provider class does not flag as supported, before any request is sent, so
a provider without the flag never serves that endpoint. A class any-llm cannot load counts as capable.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from any_llm import AnyLLM, LLMProvider

from gateway.core.config import API_ROOT
from gateway.types.model_type import ModelType


@dataclass(frozen=True)
class EndpointCapability:
    flag: str
    noun: str
    """What the refusal calls the endpoint."""


TRANSCRIPTION = EndpointCapability("SUPPORTS_AUDIO_TRANSCRIPTION", "audio transcription")
SPEECH = EndpointCapability("SUPPORTS_AUDIO_SPEECH", "speech generation")
IMAGE_GENERATION = EndpointCapability("SUPPORTS_IMAGE_GENERATION", "image generation")
IMAGE_EDIT = EndpointCapability("SUPPORTS_IMAGE_EDIT", "image editing")
EMBEDDING = EndpointCapability("SUPPORTS_EMBEDDING", "embeddings")
RERANK = EndpointCapability("SUPPORTS_RERANK", "reranking")


# Only a kind that no chat endpoint serves: an image, speech or video model may still answer on chat.
SOLE_ENDPOINT: Mapping[ModelType, EndpointCapability] = {
    "transcription": TRANSCRIPTION,
    "embedding": EMBEDDING,
    "rerank": RERANK,
}


def provider_supports(provider: LLMProvider | str, capability: EndpointCapability) -> bool:
    try:
        provider_class = AnyLLM.get_provider_class(provider)
    except Exception:  # noqa: BLE001 - an unloadable class is unknown, not unsupported
        return True
    return bool(getattr(provider_class, capability.flag, True))


def unsupported_detail(provider: LLMProvider | str, capability: EndpointCapability, alias: str | None = None) -> str:
    """An alias or policy keeps the provider behind it private, as ``MissingCredential.behind_alias`` does."""
    if alias is not None:
        subject = f"The provider behind model '{alias}'"
    else:
        subject = f"Provider '{provider.value if isinstance(provider, LLMProvider) else provider}'"
    return f"{subject} does not offer {capability.noun} through Otari. Choose another model from {API_ROOT}/models."
