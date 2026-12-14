"""Admitting a request's file search: its declaration read, its key's scope held, its stores found, before dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gateway.core.settings.tools import effective_web_search_max_calls
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.tools_exceptions import FileSearchUnavailableError
from gateway.services.tools._file_search_backend import FileSearchBackend
from gateway.services.tools._file_search_declaration import FILE_SEARCH_TOOL_NAME, read_file_search_declaration
from gateway.services.tools._web_call_cap import WebToolCallCap
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from gateway.core.config import GatewayConfig
    from gateway.models.api_keys import APIKey
    from gateway.services.tool_usage import ToolUsageTally
    from gateway.services.tools._file_search_declaration import FileSearchDeclaration
    from gateway.services.tools._file_search_seam import FileSearchPort, FileSearchSource
    from gateway.services.traces import RequestTrace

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
    async def admit(
        tools: list[dict[str, Any]] | None,
        *,
        api_key: APIKey | None,
        source: FileSearchSource | None,
        config: GatewayConfig,
    ) -> tuple[AdmittedFileSearch | None, list[dict[str, Any]] | None]:
        """The request's file search, or ``None`` where it declares none, and its other tools without it.

        Every store is looked up in the key's workspace before the model runs, so a
        model never reaches a store the request did not name, and a request naming
        one it cannot reach is refused rather than served without it.

        Raises:
            FileSearchDeclarationError: the declaration is malformed (400).
            FileSearchUnavailableError: the surface does not serve file search, or no API key made the request (400).
            KeyScopeMissingError: the key lacks ``vector-stores:read``, ``files:read`` or ``inference:run`` (403).
            FileSearchStoreNotFoundError: a store is not in the key's workspace (404).
            TenancyError: the port refused an option (its own status).
        """
        declaration, remaining = read_file_search_declaration(tools)
        if declaration is None:
            return None, tools
        if source is None:
            raise FileSearchUnavailableError(_RESPONSES_ONLY)
        if api_key is None:
            raise FileSearchUnavailableError(_KEY_REQUIRED)
        for scope in (KeyScope.VECTOR_STORES_READ, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN):
            if scope not in api_key.scopes:
                raise KeyScopeMissingError(scope, f"the {FILE_SEARCH_TOOL_NAME} tool")
        port = source.port_for(api_key)
        await port.admit(declaration.store_ids, declaration.options)
        admitted = AdmittedFileSearch(
            declaration=declaration,
            port=port,
            cap=WebToolCallCap(effective_web_search_max_calls(config)),
            include_results=source.include_results,
        )
        return admitted, remaining
