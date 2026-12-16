"""LangChain embeddings for Otari's text-only embeddings endpoint."""

from __future__ import annotations

from typing import Any, Literal

from langchain_openai import OpenAIEmbeddings
from pydantic import Field, model_validator

from ._config import gateway_settings


class OtariEmbeddings(OpenAIEmbeddings):
    """Embed text through Otari, optionally distinguishing queries from documents.

    Use a gateway model selector such as `openai:text-embedding-3-small`.
    For asymmetric retrieval, set `document_input_type` and `query_input_type`
    to the provider's corresponding input types.
    """

    model: str = Field(min_length=1)
    chunk_size: int = Field(default=96, gt=0)
    check_embedding_ctx_length: Literal[False] = False
    document_input_type: str | None = None
    query_input_type: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _otari_environment(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        settings = gateway_settings(values)
        settings["model_kwargs"] = {"encoding_format": "float", **(settings.get("model_kwargs") or {})}
        return settings

    def _options(self, input_type: str | None, kwargs: dict[str, Any]) -> dict[str, Any]:
        if input_type is not None:
            body = {**(self.model_kwargs.get("extra_body") or {}), **(kwargs.get("extra_body") or {})}
            body.setdefault("input_type", input_type)
            kwargs["extra_body"] = body
        return kwargs

    def embed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs: Any) -> list[list[float]]:
        """Embed documents in batches of raw text."""
        return super().embed_documents(texts, chunk_size, **self._options(self.document_input_type, kwargs))

    async def aembed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        """Asynchronously embed documents in batches of raw text."""
        return await super().aembed_documents(texts, chunk_size, **self._options(self.document_input_type, kwargs))

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """Embed one search query."""
        return super().embed_documents([text], **self._options(self.query_input_type, kwargs))[0]

    async def aembed_query(self, text: str, **kwargs: Any) -> list[float]:
        """Asynchronously embed one search query."""
        vectors = await super().aembed_documents([text], **self._options(self.query_input_type, kwargs))
        return vectors[0]
