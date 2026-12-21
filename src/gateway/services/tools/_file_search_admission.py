"""Admitting a request's file search: its declaration read, its key's scope held, its stores found, before dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.tools_exceptions import FileSearchDeclarationError, FileSearchUnavailableError
from gateway.exceptions.vector_stores_exceptions import VectorStoresDisabledError
from gateway.services.tools._file_search_backend import FileSearchBackend
from gateway.services.tools._file_search_declaration import (
    FILE_SEARCH_TOOL_NAME,
    MAX_LOOKUP_IDS_PER_REQUEST,
    declares_file_search,
    declares_openai_file_search,
    listed_store_ids,
    read_file_search_declaration,
)
from gateway.services.tools._web_call_cap import WebToolCallCap
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from gateway.core.config import GatewayConfig
    from gateway.models.api_keys import APIKey
    from gateway.services.tool_usage import ToolUsageTally
    from gateway.services.tools._file_search_declaration import FileSearchDeclaration
    from gateway.services.tools._file_search_seam import FileSearchPort, FileSearchSource
    from gateway.services.traces import RequestTrace

# What a key needs to search: the stores, the files' text the model reads, and the query's embedding.
_SCOPES = (KeyScope.VECTOR_STORES_READ, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN)
_RESPONSES_ONLY = "otari_file_search runs on the Responses API only, for now."
_KEY_REQUIRED = "File search needs an API key: a vector store belongs to the workspace of the key that searches it."


@dataclass(frozen=True)
class AdmittedFileSearch:
    """A request's admitted file search: what it declared, the port that searches as its key, and its allowance.

    Built once per request, so every attempt shares the one allowance of calls.
    """

    TOOL_NAME = FILE_SEARCH_TOOL_NAME

    declaration: FileSearchDeclaration
    port: FileSearchPort
    cap: WebToolCallCap
    include_results: bool

    @property
    def tool_entry(self) -> dict[str, Any]:
        """The caller's declaration of the tool."""
        return dict(self.declaration.entry)

    def backend(self, *, tally: ToolUsageTally | None, trace: RequestTrace | None) -> FileSearchBackend:
        """The tool for one opening of the request's tool loop."""
        return FileSearchBackend(
            port=self.port,
            declaration=self.declaration,
            cap=self.cap,
            include_results=self.include_results,
            tally=tally,
            trace=trace,
        )


class FileSearchAdmission:
    """How a request's file search is admitted."""

    @staticmethod
    def scopes_declared(tools: list[dict[str, Any]] | None, config: GatewayConfig) -> tuple[KeyScope, ...]:
        """The scopes a key needs for the file search ``tools`` declare, read from the body alone.

        Only ``otari_file_search`` is known to run here before any lookup; OpenAI's
        type may name OpenAI's stores, which need no scope of Otari's. Where files
        are off none is needed: admission answers that the stores are not served.
        """
        if config.files_api_enabled and any(
            declares_file_search(entry) and entry["type"] == FILE_SEARCH_TOOL_NAME for entry in tools or []
        ):
            return _SCOPES
        return ()

    @staticmethod
    async def admit(
        tools: list[dict[str, Any]] | None,
        *,
        api_key: APIKey | None,
        source: FileSearchSource | None,
        config: GatewayConfig,
    ) -> tuple[AdmittedFileSearch | None, list[dict[str, Any]] | None]:
        """The request's file search, or ``None`` where it runs none here, and its other tools without it.

        ``otari_file_search`` always runs here. OpenAI's ``file_search`` runs here
        when every store it lists is one of the key's workspace, is left in the
        tools untouched when none is (OpenAI's own stores, as on any request
        without Otari), and is refused when it mixes the two. Every store is then
        looked up in the key's workspace before the model runs, so a model never
        reaches a store the request did not name.

        Raises:
            FileSearchDeclarationError: the declaration is malformed, mixes Otari's stores with others
                (in one declaration or across two), or a function tool takes the gateway's name (400).
            FileSearchUnavailableError: the surface does not serve file search, or no API key made the request (400).
            VectorStoresDisabledError: the deployment serves no files, so no vector stores (404).
            KeyScopeMissingError: the key lacks ``vector-stores:read``, ``files:read`` or ``inference:run`` (403).
            FileSearchStoreNotFoundError: a store is not in the key's workspace (404).
            TenancyError: the port refused an option (its own status).
        """
        if not any(declares_file_search(entry) for entry in tools or []):
            return None, tools
        port = None if source is None or api_key is None else source.port_for(api_key)
        # Only a key that may read the workspace's stores has its ids looked up, so no other key can
        # learn which ids exist; for any other key OpenAI's type names OpenAI's stores.
        # A deployment that serves no files holds no stores, so OpenAI's type names OpenAI's.
        lookup = (
            port
            if config.files_api_enabled and api_key is not None and KeyScope.VECTOR_STORES_READ in api_key.scopes
            else None
        )
        left_alone = await _openai_declarations_left_alone(tools or [], lookup)
        claimed = [entry for entry in tools or [] if declares_file_search(entry) and id(entry) not in left_alone]
        if not claimed:
            return None, tools
        if left_alone:
            raise FileSearchDeclarationError(
                "this request searches this workspace's vector stores and also declares a file_search tool "
                "for OpenAI's; one request searches one or the other"
            )
        declaration, _ = read_file_search_declaration(claimed)
        assert declaration is not None  # claimed holds at least one declaration
        remaining = [tool for tool in tools or [] if not any(tool is entry for entry in claimed)]
        if source is None or port is None:
            raise FileSearchUnavailableError(_RESPONSES_ONLY if source is None else _KEY_REQUIRED)
        if not config.files_api_enabled:
            # As the vector store routes refuse every call where files are off, before any scope.
            raise VectorStoresDisabledError
        assert api_key is not None  # port is built for a key
        for scope in _SCOPES:
            if scope not in api_key.scopes:
                raise KeyScopeMissingError(scope, f"the {FILE_SEARCH_TOOL_NAME} tool")
        if any(_function_name(tool) == FILE_SEARCH_TOOL_NAME for tool in remaining):
            raise FileSearchDeclarationError(f"a function tool may not be named {FILE_SEARCH_TOOL_NAME!r}")
        await port.admit(declaration.store_ids, declaration.options)
        admitted = AdmittedFileSearch(
            declaration=declaration,
            port=port,
            cap=WebToolCallCap(config.file_search_max_calls),
            include_results=source.include_results,
        )
        return admitted, remaining or None


async def _openai_declarations_left_alone(tools: list[dict[str, Any]], port: FileSearchPort | None) -> set[int]:
    """The OpenAI ``file_search`` declarations that name no store of the key's workspace, by identity.

    Raises:
        FileSearchDeclarationError: a declaration names stores of the workspace and stores that are not.
    """
    declared = [(entry, listed_store_ids(entry)) for entry in tools if declares_openai_file_search(entry)]
    named = list(dict.fromkeys(store_id for _, ids in declared for store_id in ids or ()))
    if port is not None and len(named) > MAX_LOOKUP_IDS_PER_REQUEST:
        raise FileSearchDeclarationError(
            f"the file_search tools name {len(named)} vector stores together; a request may name at most "
            f"{MAX_LOOKUP_IDS_PER_REQUEST}"
        )
    # One lookup for every declaration, however many the request makes.
    workspace = frozenset() if port is None or not named else await port.owned(named)
    left: set[int] = set()
    for entry, ids in declared:
        owned = workspace.intersection(ids or ())
        if not owned:
            left.add(id(entry))
        elif ids is not None and len(owned) < len(ids):
            raise FileSearchDeclarationError(
                "vector_store_ids mixes this workspace's vector stores with others; "
                "a file_search tool searches Otari's stores or OpenAI's, not both"
            )
    return left


def _function_name(tool: object) -> object:
    if not isinstance(tool, dict) or tool.get("type") != "function":
        return None
    function = tool.get("function")
    return function.get("name") if isinstance(function, dict) else tool.get("name")
