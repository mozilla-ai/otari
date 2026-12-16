"""LangChain's optional standard unit suite. Run explicitly with langchain-tests installed."""

from typing import Any

import pytest
from langchain_otari import ChatOtari, OtariEmbeddings
from langchain_tests.unit_tests import ChatModelUnitTests, EmbeddingsUnitTests
from syrupy import SnapshotAssertion


def _environment(model: str) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    url = "https://gateway.example/api/v1"
    return (
        {"OTARI_API_KEY": "test", "OTARI_BASE_URL": url},
        {"model": model},
        {"openai_api_key": "test", "openai_api_base": url},
    )


class TestChatOtari(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[ChatOtari]:
        return ChatOtari

    @property
    def chat_model_params(self) -> dict[str, Any]:
        return {"model": "openai:gpt-4o", "api_key": "test"}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return _environment("openai:gpt-4o")

    @pytest.mark.xfail(
        reason="LangChain's built-in allowlist excludes Otari. Explicit loading is tested separately.",
        raises=pytest.RaisesExc(ValueError, match="Deserialization of .*langchain_otari.* is not allowed"),
        strict=True,
    )
    def test_serdes(self, model: ChatOtari, snapshot: SnapshotAssertion) -> None:
        super().test_serdes(model, snapshot)


class TestOtariEmbeddings(EmbeddingsUnitTests):
    @property
    def embeddings_class(self) -> type[OtariEmbeddings]:
        return OtariEmbeddings

    @property
    def embedding_model_params(self) -> dict[str, Any]:
        return {"model": "openai:text-embedding-3-small", "api_key": "test"}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return _environment("openai:text-embedding-3-small")
