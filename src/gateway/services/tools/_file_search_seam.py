"""What the file search tool searches through: a call's stores, one query and these options, typed hits back.

The tools domain does not reach a vector store itself. ``FileSearchPort`` is what
the tool asks, already bound to one caller's key and workspace by whoever builds
it, and what a test fakes. Charging for the query's embedding is the port's job,
once per embedding model per call: the tool only counts its calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gateway.models.api_keys import APIKey


DEFAULT_MAX_NUM_RESULTS = 10
DEFAULT_RANKER = "auto"


@dataclass(frozen=True)
class FileSearchOptions:
    """How to search, in the terms of OpenAI's ``file_search`` tool: always the request's, never the model's.

    ``filters`` is the declaration's attribute filter as OpenAI shapes it (a
    comparison or an ``and``/``or`` of them), checked for shape only.
    """

    max_num_results: int = DEFAULT_MAX_NUM_RESULTS
    filters: Mapping[str, Any] | None = None
    score_threshold: float = 0.0
    ranker: str = DEFAULT_RANKER


@dataclass(frozen=True)
class FileSearchHit:
    """One chunk that matched, with what a citation needs: its file and its place in the file."""

    file_id: str
    filename: str
    score: float
    text: str
    attributes: Mapping[str, Any] | None = None
    chunk_index: int | None = None


@dataclass(frozen=True)
class FileSearchResult:
    """One store's hits, best first, or the tag of why that store could not be searched.

    ``incomplete`` says the store may hold more matches than it answered with, as the search route's page says.
    ``files_indexing`` and ``files_failed`` count the store's files whose text a search cannot find yet or at all.
    """

    hits: Sequence[FileSearchHit]
    store_id: str = ""
    failure_tag: str | None = None
    incomplete: bool = False
    files_indexing: int = 0
    files_failed: int = 0


class FileSearchFailedError(Exception):
    """A search that could not run, named by ``tag`` alone.

    The tag is all the model, the client, the log and the trace are told, so it
    never carries a query, a chunk's text, a URL or a database's own message.
    """

    def __init__(self, tag: str) -> None:
        super().__init__(tag)
        self.tag = tag


class FileSearchPort(Protocol):
    """Searches the vector stores of one caller's workspace, as that caller."""

    async def owned(self, store_ids: Sequence[str]) -> frozenset[str]:
        """Which of ``store_ids`` are stores of the caller's workspace."""
        ...

    async def admit(self, store_ids: Sequence[str], options: FileSearchOptions) -> None:
        """Check, before the model runs, that every store and option can be served.

        Raises:
            FileSearchStoreNotFoundError: a store is not in the caller's workspace.
            TenancyError: an option the search does not serve, rendered with its own status.
        """
        ...

    async def search(self, store_ids: Sequence[str], query: str, options: FileSearchOptions) -> list[FileSearchResult]:
        """Search each store, one result per store in order, a store that failed carrying its tag.

        The caller is charged once for the query's embedding per embedding model the stores use.

        Raises:
            FileSearchFailedError: the call could not run at all.
        """
        ...


class FileSearchSource(Protocol):
    """What a route offers its requests' file search: a port for the calling key, and what ``include`` asked."""

    @property
    def include_results(self) -> bool:
        """Whether the request's ``include`` asks for ``file_search_call.results``."""
        ...

    def port_for(self, api_key: APIKey) -> FileSearchPort:
        """The port that searches as ``api_key``, in its workspace."""
        ...
