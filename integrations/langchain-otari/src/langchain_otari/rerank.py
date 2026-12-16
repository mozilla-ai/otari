"""Rerank retrieved documents through Otari."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ._config import gateway_settings


class _Result(BaseModel):
    index: int = Field(strict=True, ge=0)
    relevance_score: float = Field(strict=True, allow_inf_nan=False)


class _Response(BaseModel):
    results: list[_Result]


class OtariRerank(BaseDocumentCompressor):
    """Rank documents by relevance, keeping up to top_n results (all by default)."""

    model_config = ConfigDict(hide_input_in_errors=True, extra="forbid")

    model: str = Field(min_length=1)
    top_n: int | None = Field(default=None, gt=0, strict=True)
    base_url: str
    api_key: SecretStr = Field(exclude=True, repr=False)

    def __init__(self, *, model: str, top_n: int | None = None, **settings: Any) -> None:
        super().__init__(**gateway_settings({"model": model, "top_n": top_n, **settings}))

    def _request(
        self, client: httpx.Client | httpx.AsyncClient, documents: Sequence[Document], query: str
    ) -> httpx.Request:
        body: dict[str, Any] = {"model": self.model, "query": query, "documents": [d.page_content for d in documents]}
        if self.top_n is not None:
            body["top_n"] = min(self.top_n, len(documents))
        return client.build_request(
            "POST",
            f"{self.base_url.rstrip('/')}/rerank",
            headers={"Authorization": f"Bearer {self.api_key.get_secret_value()}"},
            json=body,
        )

    def _ranked(self, documents: Sequence[Document], response: httpx.Response) -> list[Document]:
        response.raise_for_status()
        results = _Response.model_validate_json(response.content).results
        seen: set[int] = set()
        ranked = []
        for result in results[: self.top_n]:
            if result.index >= len(documents) or result.index in seen:
                raise ValueError("Otari returned an out-of-range or duplicate rerank index.")
            seen.add(result.index)
            document = documents[result.index].model_copy(deep=True)
            document.metadata["relevance_score"] = result.relevance_score
            ranked.append(document)
        return ranked

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> list[Document]:
        """Return scored copies in gateway order."""
        documents = tuple(documents)
        if not documents:
            return []
        with httpx.Client(timeout=60) as client:
            response = client.send(self._request(client, documents, query))
        return self._ranked(documents, response)

    async def acompress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> list[Document]:
        """Asynchronously return scored copies in gateway order."""
        documents = tuple(documents)
        if not documents:
            return []
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.send(self._request(client, documents, query))
        return self._ranked(documents, response)
