"""LangChain documents from Otari's direct web endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Annotated, Any

from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from .tools import _FetchEndpoint, _FetchResponse, _Result, _SearchEndpoint, _SearchInput


def _documents(results: list[_Result]) -> list[Document]:
    return [Document(page_content=item.snippet, metadata={"source": item.url, "title": item.title}) for item in results]


class OtariSearchRetriever(_SearchEndpoint, BaseRetriever):
    """Retrieve search snippets in gateway order without fetching pages."""

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return _documents(self._search(_SearchInput(query=query).query))

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        return _documents(await self._asearch(_SearchInput(query=query).query))


def _document(url: str, page: _FetchResponse) -> Document:
    return Document(
        page_content=page.text,
        metadata={"source": page.final_url, "requested_url": url, "title": page.title, "truncated": page.truncated},
    )


class OtariWebLoader(_FetchEndpoint, BaseLoader):
    """Fetch one public page at a time in input order."""

    urls: tuple[Annotated[str, Field(min_length=1)], ...]

    def __init__(self, urls: str | Sequence[str], **settings: Any) -> None:
        super().__init__(urls=[urls] if isinstance(urls, str) else urls, **settings)

    def lazy_load(self) -> Iterator[Document]:
        for url in self.urls:
            yield _document(url, self._fetch(url))

    async def alazy_load(self) -> AsyncIterator[Document]:
        for url in self.urls:
            yield _document(url, await self._afetch(url))
