"""The Responses route's file search: the vector stores of the calling key's workspace, searched as that key.

``RouteFileSearch`` is the ``FileSearchSource`` the route hands the pipeline.
Its port looks every declared store up through the vector store service as
the key reaches it, so a store of another workspace, or another member's
private store, answers exactly as one that does not exist, and searches
through ``VectorStoreSearch``.

Each search runs on a session of its own: a streamed response outlives the
request's session. The query is embedded by the search route's own
``PassthroughQueryEmbedder``, as a side call of the model request: the key's
model allowlist, country rules and budgets apply, the embedding is reserved and
settled, and it is written as one usage row in the request's group under the
tool's label. The rate limit was counted when the request arrived, and no
response headers are set: a stream has sent them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gateway.api.deps import build_budget_service, get_unit_of_work
from gateway.api.deps.vector_stores import get_vector_store_search
from gateway.api.key_scopes import may_read_files
from gateway.api.routes._vector_store_search import PassthroughQueryEmbedder
from gateway.core.database import create_session
from gateway.exceptions.vector_stores_exceptions import VectorStoresDisabledError
from gateway.log_config import logger
from gateway.models.usage import FILE_SEARCH_EMBEDDING_ENDPOINT
from gateway.services.tools import AdmittedFileSearch, FileSearchFailedError, FileSearchResult, VectorStoreFileSearch
from gateway.services.vector_stores import StoreCaller
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastapi import Request

    from gateway.core.config import GatewayConfig
    from gateway.models.api_keys import APIKey
    from gateway.services.log_writer import LogWriter
    from gateway.services.tools import FileSearchOptions
    from gateway.services.vector_stores import VectorDatabaseOpener, VectorStoreService

# The ``include`` value that asks for each file search call's results, which no provider is sent.
FILE_SEARCH_RESULTS_INCLUDE = "file_search_call.results"


def _caller(api_key: APIKey) -> StoreCaller:
    return StoreCaller(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id,
        may_read_files=may_read_files(api_key),
        api_key_id=api_key.id,
        may_run_inference=KeyScope.INFERENCE_RUN in api_key.scopes,
    )


class _KeyFileSearch:
    """Searches the stores one key reaches, as that key."""

    def __init__(self, api_key: APIKey, source: RouteFileSearch) -> None:
        self._api_key = api_key
        self._caller = _caller(api_key)
        self._source = source

    async def owned(self, store_ids: Sequence[str]) -> frozenset[str]:
        # A deployment that serves no files holds no vector stores, so every id is someone else's.
        if not self._source.config.files_api_enabled:
            return frozenset()
        return frozenset(await self._source.stores.reachable_store_ids(self._caller, store_ids))

    async def admit(self, store_ids: Sequence[str], options: FileSearchOptions) -> None:
        if not self._source.config.files_api_enabled:
            # As the vector store routes refuse every call where files are off.
            raise VectorStoresDisabledError
        VectorStoreFileSearch.options(options)
        reached = await self._source.stores.reachable_store_ids(self._caller, store_ids)
        VectorStoreFileSearch.check_reached(store_ids, reached)

    async def search(self, store_ids: Sequence[str], query: str, options: FileSearchOptions) -> list[FileSearchResult]:
        source = self._source
        results: list[FileSearchResult] | None = None
        try:
            search_options = VectorStoreFileSearch.options(options)
            async with create_session() as db:
                embedder = PassthroughQueryEmbedder(
                    raw_request=source.raw_request,
                    response=None,
                    api_key=self._api_key,
                    db=db,
                    config=source.config,
                    log_writer=source.log_writer,
                    budgets=build_budget_service(db),
                    endpoint=FILE_SEARCH_EMBEDDING_ENDPOINT,
                    user=source.user,
                    within_request=source.request_id,
                )
                stores = VectorStoreFileSearch(
                    get_vector_store_search(get_unit_of_work(db), source.config, source.databases),
                    embedder,
                    self._caller,
                    deadline=source.config.file_search_call_timeout,
                )
                results = await stores.run(store_ids, query, search_options)
        except Exception as exc:  # noqa: BLE001 - every failure reaches the model as a tag, never as its text
            if results is None:
                raise FileSearchFailedError(VectorStoreFileSearch.failure_tag(exc)) from None
            # The stores were searched and their usage written; only closing the session failed.
            logger.warning("Closing a file search's session failed: %s", type(exc).__name__)
        return results


class RouteFileSearch:
    """The file search a Responses request may run, and whether its ``include`` asks for the results."""

    def __init__(
        self,
        *,
        stores: VectorStoreService,
        include: object,
        raw_request: Request,
        config: GatewayConfig,
        log_writer: LogWriter,
        databases: VectorDatabaseOpener,
        user: str | None,
        request_id: str | None,
    ) -> None:
        self.stores = stores
        self.user = user
        self.request_id = request_id
        self.raw_request = raw_request
        self.config = config
        self.log_writer = log_writer
        self.databases = databases
        self._include_results = isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include

    @property
    def include_results(self) -> bool:
        return self._include_results

    def port_for(self, api_key: APIKey) -> _KeyFileSearch:
        return _KeyFileSearch(api_key, self)


def file_search_request_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` as a provider is sent them for a request the gateway runs file search for.

    ``include`` loses ``file_search_call.results``, which only the gateway answers, and a
    ``tool_choice`` that names file search, alone or in an ``allowed_tools`` list, names the
    gateway's function instead.
    """
    include = fields.get("include")
    if isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include:
        kept = [item for item in include if item != FILE_SEARCH_RESULTS_INCLUDE]
        if kept:
            fields["include"] = kept
        else:
            fields.pop("include")
    choice = fields.get("tool_choice")
    if _names_file_search(choice):
        fields["tool_choice"] = _GATEWAY_FUNCTION
    elif isinstance(choice, dict) and choice.get("type") == "allowed_tools" and isinstance(choice.get("tools"), list):
        fields["tool_choice"] = {
            **choice,
            "tools": [_GATEWAY_FUNCTION if _names_file_search(tool) else tool for tool in choice["tools"]],
        }
    return fields


_GATEWAY_FUNCTION = {"type": "function", "name": AdmittedFileSearch.TOOL_NAME}


def _names_file_search(entry: object) -> bool:
    return isinstance(entry, dict) and entry.get("type") in ("file_search", AdmittedFileSearch.TOOL_NAME)
