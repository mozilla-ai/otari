"""The Responses route's file search: the vector stores of the calling key's workspace, searched as that key.

``RouteFileSearch`` is the ``FileSearchSource`` the route hands the pipeline.
Its port looks every declared store up in the key's workspace through the
vector store service, so a store of another workspace answers exactly as one
that does not exist.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gateway.api.key_scopes import may_read_files
from gateway.exceptions.tools_exceptions import FileSearchStoreNotFoundError
from gateway.exceptions.vector_stores_exceptions import VectorStoreNotFoundError, VectorStoresDisabledError
from gateway.services.tools import AdmittedFileSearch, FileSearchFailedError
from gateway.services.vector_stores import StoreCaller
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gateway.models.api_keys import APIKey
    from gateway.services.tools import FileSearchOptions, FileSearchResult
    from gateway.services.vector_stores import VectorStoreService

# The ``include`` value that asks for each file search call's results, which no provider is sent.
FILE_SEARCH_RESULTS_INCLUDE = "file_search_call.results"
_SEARCH_NOT_BUILT_TAG = "search_unavailable"


def _caller(api_key: APIKey) -> StoreCaller:
    return StoreCaller(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id or "",
        may_read_files=may_read_files(api_key),
        api_key_id=api_key.id,
        may_run_inference=KeyScope.INFERENCE_RUN in api_key.scopes,
    )


class _KeyFileSearch:
    """Searches the stores of one key's workspace, as that key."""

    def __init__(self, caller: StoreCaller, stores: VectorStoreService) -> None:
        self._caller = caller
        self._stores = stores

    async def admit(self, store_ids: Sequence[str], options: FileSearchOptions) -> None:
        del options
        for store_id in store_ids:
            try:
                await self._stores.get_store(self._caller, store_id)
            except (VectorStoreNotFoundError, VectorStoresDisabledError):
                raise FileSearchStoreNotFoundError(store_id) from None

    async def search(self, store_id: str, query: str, options: FileSearchOptions) -> FileSearchResult:
        # Wired to the vector store search service when it lands; until then every call fails closed.
        del store_id, query, options
        raise FileSearchFailedError(_SEARCH_NOT_BUILT_TAG)


class RouteFileSearch:
    """The file search a Responses request may run, and whether its ``include`` asks for the results."""

    def __init__(self, *, stores: VectorStoreService, include: object) -> None:
        self._stores = stores
        self._include_results = isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include

    @property
    def include_results(self) -> bool:
        return self._include_results

    def port_for(self, api_key: APIKey) -> _KeyFileSearch:
        return _KeyFileSearch(_caller(api_key), self._stores)


def file_search_request_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` as a provider is sent them for a request the gateway runs file search for.

    ``include`` loses ``file_search_call.results``, which only the gateway answers, and a
    ``tool_choice`` that forces file search forces the gateway's function instead.
    """
    include = fields.get("include")
    if isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include:
        kept = [item for item in include if item != FILE_SEARCH_RESULTS_INCLUDE]
        if kept:
            fields["include"] = kept
        else:
            fields.pop("include")
    choice = fields.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") in ("file_search", AdmittedFileSearch.TOOL_NAME):
        fields["tool_choice"] = {"type": "function", "name": AdmittedFileSearch.TOOL_NAME}
    return fields
