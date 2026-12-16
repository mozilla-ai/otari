from typing import Any

from any_llm import LLMProvider

from gateway.exceptions.inference_exceptions import EmbeddingOptionUnsupportedError

# Other providers ignore input_type or reject it as an unexpected argument.
_INPUT_TYPE_PROVIDERS = frozenset({LLMProvider.COHERE, LLMProvider.VOYAGE})


def embedding_provider_options(provider: LLMProvider, *, selector: str, input_type: str | None) -> dict[str, Any]:
    if input_type is None:
        return {}
    if provider not in _INPUT_TYPE_PROVIDERS:
        raise EmbeddingOptionUnsupportedError("input_type", selector)
    return {"input_type": input_type}
