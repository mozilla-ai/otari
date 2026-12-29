from fastapi import status

from gateway.exceptions import TenancyConflictError, TenancyError, TenancyForbiddenError


class McpCatalogSyncDisabledError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("The MCP catalog is turned off on this deployment (mcp_catalog_sync is 'off')")


class McpCatalogSyncForbiddenError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Loading the MCP catalog takes a workspace you may add MCP servers to")


class McpCatalogSyncTooSoonError(TenancyError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS

    def __init__(self, minutes: int) -> None:
        super().__init__(f"The MCP catalog was loaded recently; try again in {minutes} minutes")
