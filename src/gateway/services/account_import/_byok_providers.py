"""Which Otari provider an OpenRouter BYOK provider slug becomes. Pure."""

from typing import NamedTuple

from gateway.schemas.account_import import ProviderKeyFit


class ProviderMapping(NamedTuple):
    provider: str | None
    fit: ProviderKeyFit


# A key the admin can paste as it is: one secret, no other settings.
_PASTEABLE: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google-ai-studio": "gemini",
    "mistral": "mistral",
    "groq": "groq",
    "together": "together",
    "fireworks": "fireworks",
    "deepinfra": "deepinfra",
    "deepseek": "deepseek",
    "xai": "xai",
    "cerebras": "cerebras",
    "cohere": "cohere",
    "perplexity": "perplexity",
    "sambanova": "sambanova",
    "nebius": "nebius",
    "moonshotai": "moonshot",
    "z-ai": "zai",
    "minimax": "minimax",
    "inception": "inception",
}

# A credential that needs a region, a project or an endpoint beside the secret, set on the Provider keys page.
_NEEDS_SETTINGS: dict[str, str] = {
    "amazon-bedrock": "bedrock",
    "amazon-bedrock/claude-on-aws": "bedrock",
    "google-vertex": "vertexai",
    "azure": "azureopenai",
}


def map_byok_provider(slug: str) -> ProviderMapping:
    """The Otari provider for an OpenRouter BYOK provider slug, and how the admin moves the key."""
    if slug in _PASTEABLE:
        return ProviderMapping(_PASTEABLE[slug], "pasteable")
    if slug in _NEEDS_SETTINGS:
        return ProviderMapping(_NEEDS_SETTINGS[slug], "needs_settings")
    return ProviderMapping(None, "unsupported")


def mapped_providers() -> frozenset[str]:
    """Every Otari provider a slug maps to."""
    return frozenset(_PASTEABLE.values()) | frozenset(_NEEDS_SETTINGS.values())
