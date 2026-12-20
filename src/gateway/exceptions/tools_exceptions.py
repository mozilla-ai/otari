import uuid
from enum import StrEnum

from fastapi import status

from gateway.core.error_codes import (
    MCP_OAUTH_ISSUER_CHANGED,
    MCP_SIGN_IN_REQUIRED,
    PRICING_REQUIRED,
    REQUEST_MCP_SERVERS_DISALLOWED,
    WEB_ACCESS_DISABLED,
)
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)


class WorkspaceMcpServerNotFoundError(TenancyNotFoundError):
    def __init__(self, mcp_server_id: object):
        super().__init__(f"MCP server {mcp_server_id} not found")


class WorkspaceMcpServerAccessDeniedError(WorkspaceMcpServerNotFoundError):
    """Answered exactly as an unknown server; it carries the server and the deciding rule only so a
    trace can record what the caller could not be told.
    """

    def __init__(self, mcp_server_id: object, *, name: str, decided_by: str):
        super().__init__(mcp_server_id)
        self.mcp_server_id = mcp_server_id
        self.name = name
        self.decided_by = decided_by


class WorkspaceMcpServerGrantNotFoundError(TenancyNotFoundError):
    def __init__(self, grant_id: object):
        super().__init__(f"MCP server grant {grant_id} not found")


class WorkspaceMcpServerKeyNotFoundError(TenancyNotFoundError):
    def __init__(self, api_key_id: str):
        super().__init__(f"Key '{api_key_id}' is not a key of this workspace")


class WorkspaceMcpServerGrantSubjectError(TenancyValidationError): ...


class WorkspaceMcpServerAlreadyExistsError(TenancyConflictError):
    """Refused rather than collapsed onto the existing row: the tool loop labels tools by server
    name, so reuse would point a request at a different endpoint than configured.
    """

    def __init__(self, workspace_id: object, name: object):
        super().__init__(f"Workspace {workspace_id} already has an MCP server named '{name}'")


class McpServerNameTakenError(TenancyConflictError):
    """A workspace reaches its own servers and its organization's under one set of names, since the
    tool loop labels tools by server name.
    """

    def __init__(self, name: object):
        super().__init__(f"An MCP server named '{name}' is already available to this organization's workspaces")


class McpServerFoldError(TenancyValidationError): ...


class McpServerIsOrganizationsError(TenancyConflictError):
    def __init__(self, name: object):
        super().__init__(
            f"MCP server '{name}' is your organization's: its owners and admins change it, and this workspace "
            "changes only its own settings on it"
        )


class WorkspaceMcpServerUnsafeUrlError(TenancyValidationError):
    """Carries the reason verbatim, naming the host and range; this surface is management-gated, not
    a caller-supplied endpoint.
    """

    def __init__(self, reason: str):
        super().__init__(reason)


class WorkspaceMcpServerLimitReachedError(TenancyValidationError):
    """A resolved request opens a session to every server it names, so the cap bounds the fan-out
    one workspace can ask a gateway process for.
    """

    def __init__(self, workspace_id: object, limit: int):
        super().__init__(f"Workspace {workspace_id} already has the maximum of {limit} MCP servers")


class WorkspaceMcpServerCheckBusyError(TenancyError):
    """A 429 rather than a 503: it clears within seconds, and a 5xx renders as a generic internal
    error, hiding that the caller should retry shortly.
    """

    status_code = status.HTTP_429_TOO_MANY_REQUESTS

    def __init__(self) -> None:
        super().__init__("Too many MCP server checks are running on this gateway; try again shortly")


class McpServerRequestNotFoundError(TenancyNotFoundError):
    def __init__(self, request_id: object):
        super().__init__(f"MCP server request {request_id} not found")


class McpCatalogServerNotListedError(TenancyNotFoundError):
    def __init__(self, catalog_name: str):
        super().__init__(f"The MCP catalog lists no server named {catalog_name}")


class McpServerAlreadyRequestedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("You already asked for this server; the request is waiting for an admin")


class McpServerAlreadyAddedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("This workspace already has that server")


class McpServerRequestDecidedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("This request was already answered or withdrawn")


class McpServerRequestPendingError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("This request is still waiting for an answer")


class McpServerRequestLimitError(TenancyError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS


class ContainerOnManagedCredentialError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "container cannot be used on this route: it resolves to a provider account this gateway "
            "manages on behalf of many workspaces, and a container, file or skill id addresses state "
            "on that account rather than on your workspace. Attach the file as an input item, or use a "
            "model served by your own provider key."
        )


class McpSignInRequiredError(TenancyForbiddenError):
    """Not a missing server: access admitted it and the user's sign-in is what is absent."""

    error_code = MCP_SIGN_IN_REQUIRED

    def __init__(self, mcp_server_id: uuid.UUID, *, name: str, user_id: str):
        super().__init__(
            f"MCP server '{name}' ({mcp_server_id}) uses each user's own account, and this user has not "
            "signed in to it yet. Connect it under MCP servers in the dashboard."
        )
        self.mcp_server_id = mcp_server_id
        self.name = name
        self.user_id = user_id


class McpCheckSignInRequiredError(TenancyConflictError):
    """A check never borrows anyone's connection and the server holds no token of its own, so a
    check starts with a sign-in. The message is for the dashboard, which offers it.
    """

    def __init__(self) -> None:
        super().__init__("Checking a Personal server needs a sign-in. Use Check, which opens one.")


class McpConnectionUnavailableError(TenancyError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self, mcp_server_id: uuid.UUID):
        super().__init__(f"The sign-in to MCP server {mcp_server_id} could not be renewed; try again shortly")
        self.mcp_server_id = mcp_server_id


class McpConnectionNotFoundError(TenancyNotFoundError):
    def __init__(self, mcp_server_id: object):
        super().__init__(f"No connection to MCP server {mcp_server_id}")


class McpConnectionModeError(TenancyConflictError):
    def __init__(self, mcp_server_id: object, *, mode: str = "shared"):
        super().__init__(
            f"MCP server {mcp_server_id} uses one shared account; members do not sign in to it"
            if mode == "shared"
            else f"MCP server {mcp_server_id} uses each member's own account; it has no shared one"
        )


class McpConnectionSetupError(TenancyValidationError): ...


class McpOAuthIssuerChangedError(McpConnectionSetupError):
    """Refused before the client's secret is sent: a server naming a new authorization server might
    collect secrets; a manager approves by saving the client again.
    """

    error_code = MCP_OAUTH_ISSUER_CHANGED

    def __init__(self, *, organization: bool = False) -> None:
        who = (
            "An organization owner or admin must save the OAuth client again, under Settings on the server's "
            "page in Organization > MCP servers,"
            if organization
            else "A workspace admin must save the OAuth client again, under Settings on the server's page,"
        )
        super().__init__(
            "This server now sends sign-ins to a different authorization server than the one its OAuth client "
            f"was saved for. {who} to approve the new sign-in server."
        )


class McpConnectionFlowError(TenancyValidationError): ...


class McpSignInLinkUsedError(McpConnectionFlowError):
    def __init__(self) -> None:
        super().__init__("This sign-in link was already used. Ask again for a new one.")


class McpSignInLinkOtherUserError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("This sign-in link was made for another user")


class McpSignInLinkNeedsSessionError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("This sign-in link continues only in a dashboard session of the user it was made for")


class WorkspaceMcpServerCheckOriginError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "A stored server's credential is only sent to that server's own URL. "
            "To test another address, enter a token for it."
        )


class WorkspaceMcpServerTokenRequiredError(TenancyValidationError):
    """The token is write-only, so a manager never shown it must not have it sent to an address they
    chose, including a new path on the same host.
    """

    def __init__(self) -> None:
        super().__init__(
            "The stored token was entered for the server's old URL, so it is not sent to a new one. "
            "Enter the token for the new URL, or remove the stored one."
        )


class McpConnectionUpstreamError(TenancyValidationError):
    """A 4xx and not a 502, so the person signing in sees what failed; the message is written here
    and never repeats what the remote party sent.
    """


class McpServerDeclarationError(TenancyValidationError): ...


class RequestMcpServersDisallowedError(McpServerDeclarationError):
    error_code = REQUEST_MCP_SERVERS_DISALLOWED


class McpServerConfigurationError(TenancyError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


class CodeExecutionDeclarationError(TenancyValidationError): ...


class CodeExecutionRefusedError(TenancyForbiddenError): ...


class CodeExecutionContainerBusyError(TenancyConflictError): ...


class WebToolDeclarationError(TenancyValidationError): ...


class WebSearchInterceptedError(TenancyForbiddenError): ...


class WebToolExecutorPinnedError(TenancyForbiddenError): ...


class WebAccessRefusedError(Exception):
    error_code: str | None = None

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def workspace_switch_hint(page: str) -> str:
    return f"An owner or admin of the workspace allows it under Tools > {page} in the dashboard."


class WebAccessNotEnabledError(WebAccessRefusedError):
    error_code = WEB_ACCESS_DISABLED

    def __init__(self) -> None:
        super().__init__(f"web access is not enabled for this workspace. {workspace_switch_hint('Web search')}")


class WebAccessToolNotAuthorizedError(WebAccessRefusedError):
    def __init__(self) -> None:
        super().__init__("A requested managed web tool is not authorized for this workspace")


class WebSearchNotEnabledError(WebAccessRefusedError):
    error_code = WEB_ACCESS_DISABLED

    def __init__(self) -> None:
        super().__init__(f"web search is not enabled for this workspace. {workspace_switch_hint('Web search')}")


class WebSearchPolicyResolutionFailure(StrEnum):
    """A member carries the message a caller sees; its value names the cause, which a caller never
    sees.
    """

    def __new__(cls, cause: str, message: str) -> "WebSearchPolicyResolutionFailure":
        member = str.__new__(cls, cause)
        member._value_ = cause
        member.message = message
        return member

    message: str

    STORED_POLICY_INVALID = (
        "a stored domain rule is invalid",
        "Web search configuration contains an invalid domain rule",
    )


class WebSearchPolicyResolutionFailedError(Exception):
    def __init__(self, reason: WebSearchPolicyResolutionFailure) -> None:
        super().__init__(reason.message)
        self.message = reason.message
        self.reason = reason


class WorkspaceWebSearchDomainsExcludedError(TenancyForbiddenError):
    """Refused rather than run, because an empty effective allow-list is read as no allow-list (an
    empty list is falsy), which would turn the narrowest policy into none.
    """

    def __init__(self) -> None:
        super().__init__("The requested search domains are not permitted for this workspace")


class SandboxToolsUnrunnableError(TenancyValidationError):
    """Refused at write because a policy that looks like a refinement but resolves to an empty tool
    set would 403 every request, with users as the operator's only signal.
    """

    def __init__(self, served: tuple[str, ...]):
        super().__init__(
            "A code-execution tool list must name at least one tool this deployment serves "
            f"({', '.join(served)}). Use enabled=false to refuse the workspace instead."
        )


class SandboxImageNotAllowedError(TenancyValidationError):
    """A 400 rather than a 403: the caller has the role, the value is what is refused."""


class SandboxCredentialRefusedError(TenancyValidationError): ...


class McpSessionsInterruptedError(Exception):
    def __init__(self) -> None:
        super().__init__("MCP sessions were canceled before they opened")


class WebSearchKeyNotFoundError(TenancyNotFoundError):
    def __init__(self, key_id: object):
        super().__init__(f"Web search key {key_id} not found")


class WebSearchKeyUnknownProviderError(TenancyValidationError):
    def __init__(self, provider: str, known: tuple[str, ...], *, kind: str = "search"):
        super().__init__(f"Unknown web {kind} provider '{provider}'. Use one of: {', '.join(known)}")


class WebSearchKeyIncompleteError(TenancyValidationError):
    """Without it, a call would take the server's own settings, or run keyless from the server's
    address.
    """

    def __init__(self, provider: str, missing: str):
        super().__init__(f"A key on {provider} needs {missing}")


class WebSearchKeyOptionsUnreadableError(TenancyValidationError):
    """Taken literally, the mask would be stored as the value and sent to the provider."""

    def __init__(self) -> None:
        super().__init__(
            "A masked option keeps the stored value, and there is none that can be read back. "
            "Enter the options in full."
        )


class WebSearchKeyOptionsSealedError(TenancyValidationError):
    """Replacing or moving the options would drop a secret the right encryption key could still open."""

    def __init__(self) -> None:
        super().__init__(
            "This key's stored options cannot be decrypted with the current encryption key. "
            "Restore the key they were saved with before changing this key's options or address."
        )


class WebSearchKeySettingRefusedError(TenancyValidationError):
    def __init__(self, field: str, problem: str):
        super().__init__(f"{field}: {problem}")


class WebSearchKeyCredentialRequiredError(TenancyValidationError):
    """The next call would send the stored credential to the new host, and an organization admin
    only reads a key's ``last4``.
    """

    def __init__(self) -> None:
        super().__init__(
            "Changing a key's api_base sends its credentials to the new host: "
            "send api_key, and any hidden options credential, again in the same request"
        )


class WebSearchKeyNameRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A web search key needs a name")


class WebSearchKeyMalformedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A web search key cannot contain whitespace or control characters")


class WebSearchKeyAlreadyExistsError(TenancyConflictError):
    def __init__(self, provider: str, name: str, *, kind: str = "search"):
        super().__init__(f"The organization already has a {provider} web {kind} key named '{name}'")


class WebSearchKeyArchivedError(TenancyValidationError):
    def __init__(self, key_id: object):
        super().__init__(f"Web search key {key_id} is archived; restore it first")


class WebSearchKeyNotArchivedError(TenancyValidationError):
    def __init__(self, key_id: object):
        super().__init__(f"Web search key {key_id} is not archived; archive it before deleting it")


class WebSearchKeyDefaultConflictError(TenancyConflictError):
    def __init__(self, kind: str):
        super().__init__(f"Another web {kind} key became the default at the same time; retry")


class WorkspaceWebSearchKeyOverrideConflictError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A web search key cannot be both pinned and turned off for a workspace")


class SearchToolOptionsUnreadableError(TenancyValidationError):
    """Taken literally, the mask would be stored as the value and sent to the backend."""

    def __init__(self) -> None:
        super().__init__(
            "A masked option keeps the stored value, and there is none that can be read back. "
            "Enter the options in full."
        )


class SearchToolRefusedError(TenancyValidationError):
    """A 422, the status the same route's request validation answers with."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT


class SearchToolNotFoundError(TenancyNotFoundError):
    def __init__(self, name: str):
        super().__init__(f"No search or fetch instance '{name}'.")


class StoredSearchToolNotFoundError(TenancyNotFoundError):
    """The message says when the name is a config-file instance or the built-in fetcher, which the
    API cannot change.
    """


class SearchToolAlreadyStoredError(TenancyConflictError): ...


class SearchToolChangedError(TenancyError):
    status_code = status.HTTP_412_PRECONDITION_FAILED

    def __init__(self) -> None:
        super().__init__("This search tool was modified since you loaded it; reload and retry.")


class SearchToolKeyUnstorableError(TenancyValidationError):
    """The message is the secret box's own, which carries no key material."""


class SearchToolMisconfiguredError(TenancyValidationError):
    def __init__(self, name: str, problem: str | None = None):
        super().__init__(problem or f"Search tool '{name}' is not configured correctly.")


class SearchToolSelectionError(TenancyValidationError): ...


class DirectToolFailedError(TenancyError):
    """``message`` is for the usage row and log only since it can quote the upstream body;
    ``internal`` marks a gateway-side failure.
    """

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(
        self, message: str, *, headers: dict[str, str], upstream_status: int | None, internal: bool = False
    ) -> None:
        super().__init__(message)
        self.headers = headers
        self.upstream_status = upstream_status
        self.internal = internal


class DirectSearchFailedError(DirectToolFailedError): ...


class DirectFetchFailedError(DirectToolFailedError): ...


class DirectFetchNotEnabledError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "Web fetch is disabled on this gateway, so POST /api/v1/fetch is not served. "
            "Set web_fetch_enabled: true in config.yml, or OTARI_WEB_FETCH_ENABLED=true, to serve it."
        )


class DirectFetchUrlRefusedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "The URL cannot be fetched: it is not a valid public http or https URL, "
            "its host cannot be resolved, or it names a private address."
        )


class DirectFetchDomainRefusedError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("The URL is disallowed by this workspace's web access policy.")


class DirectToolCallError(TenancyError):
    def __init__(self, message: str, *, status_code: int, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers


class FundsCheckFailedError(Exception):
    def __init__(self, description: str) -> None:
        super().__init__(description)
        self.description = description


class GatewayToolPricingRequiredError(TenancyError):
    status_code = status.HTTP_402_PAYMENT_REQUIRED
    error_code: str = PRICING_REQUIRED


class WebSearchOptionRefusedError(TenancyValidationError):
    def __init__(self, key: str, problem: str):
        super().__init__(f"provider_options: {problem}.")
        self.key = key


class WebSearchCredentialRefusedError(TenancyError):
    """A credential missing its key or base URL would be filled from server settings so the
    deployment's key serves the tenant; a 502.
    """

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self, provider: str, problem: str) -> None:
        super().__init__(f"The workspace's {provider} credential {problem}.")
        self.provider = provider


__all__ = [
    "McpConnectionFlowError",
    "McpConnectionModeError",
    "McpConnectionNotFoundError",
    "McpConnectionSetupError",
    "McpConnectionUnavailableError",
    "McpConnectionUpstreamError",
    "McpSignInRequiredError",
    "McpServerNameTakenError",
    "McpServerIsOrganizationsError",
    "McpServerFoldError",
    "DirectFetchDomainRefusedError",
    "DirectFetchFailedError",
    "DirectFetchNotEnabledError",
    "DirectFetchUrlRefusedError",
    "DirectSearchFailedError",
    "DirectToolCallError",
    "DirectToolFailedError",
    "FileSearchDeclarationError",
    "FileSearchStoreNotFoundError",
    "FileSearchUnavailableError",
    "FundsCheckFailedError",
    "McpSessionsInterruptedError",
    "SandboxCredentialRefusedError",
    "SandboxImageNotAllowedError",
    "SandboxToolsUnrunnableError",
    "SearchToolAlreadyStoredError",
    "SearchToolChangedError",
    "SearchToolKeyUnstorableError",
    "SearchToolMisconfiguredError",
    "SearchToolNotFoundError",
    "SearchToolOptionsUnreadableError",
    "SearchToolRefusedError",
    "SearchToolSelectionError",
    "StoredSearchToolNotFoundError",
    "WebAccessNotEnabledError",
    "WebAccessRefusedError",
    "WebAccessToolNotAuthorizedError",
    "WebSearchCredentialRefusedError",
    "WebSearchNotEnabledError",
    "WebSearchOptionRefusedError",
    "WebSearchPolicyResolutionFailedError",
    "WebSearchPolicyResolutionFailure",
    "WorkspaceMcpServerAlreadyExistsError",
    "WorkspaceMcpServerLimitReachedError",
    "WorkspaceMcpServerNotFoundError",
    "WorkspaceMcpServerTokenRequiredError",
    "WorkspaceMcpServerUnsafeUrlError",
    "WorkspaceWebSearchDomainsExcludedError",
]


class McpLogoInvalidError(TenancyError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__("The logo must be a PNG of at most 512 KB, and the tile auto, always or never")


class FileSearchDeclarationError(TenancyValidationError):
    """A request's file search declaration is malformed or asks for something the tool does not serve."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"Invalid file search tool: {detail}")


class FileSearchUnavailableError(TenancyValidationError):
    """A request declared file search where it cannot run: on a surface that does not serve it, or with no key."""


class FileSearchStoreNotFoundError(TenancyNotFoundError):
    """A declared vector store is not in the calling key's workspace: unknown, or another workspace's.

    One answer for both, so the refusal says nothing about stores the caller cannot see.
    """

    def __init__(self, store_id: str) -> None:
        super().__init__(f"Vector store {store_id!r} not found")
