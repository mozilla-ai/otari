"""OpenRouter BYOK provider slugs map onto providers Otari can store a key for."""

from any_llm import LLMProvider

from gateway.services.account_import._byok_providers import map_byok_provider, mapped_providers


def test_every_mapped_provider_is_one_any_llm_knows() -> None:
    known = {provider.value for provider in LLMProvider}
    assert mapped_providers() <= known


def test_a_single_secret_provider_is_pasteable() -> None:
    assert map_byok_provider("google-ai-studio") == ("gemini", "pasteable")
    assert map_byok_provider("openai") == ("openai", "pasteable")


def test_a_cloud_provider_needs_its_settings() -> None:
    assert map_byok_provider("amazon-bedrock") == ("bedrock", "needs_settings")
    assert map_byok_provider("google-vertex") == ("vertexai", "needs_settings")
    assert map_byok_provider("azure") == ("azureopenai", "needs_settings")


def test_a_provider_otari_has_no_driver_for_stays_behind() -> None:
    assert map_byok_provider("baidu") == (None, "unsupported")
