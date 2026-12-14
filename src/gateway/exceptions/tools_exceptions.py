"""Errors that the tools domain may raise, each carrying the status it renders as."""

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
    """A stored server the caller's access list grants nothing on.

    Answered exactly as an unknown server, which is why it is one; it carries the server and the rule that
    decided, for a trace to record what the caller could not be told.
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
    """A key looked up for its access to a workspace's servers is not a key of that workspace."""

    def __init__(self, api_key_id: str):
        super().__init__(f"Key '{api_key_id}' is not a key of this workspace")


class WorkspaceMcpServerGrantSubjectError(TenancyValidationError):
    """A grant names a key or user outside the server's workspace, or would pass a server's grant cap."""


class WorkspaceMcpServerAlreadyExistsError(TenancyConflictError):
    """A workspace already has an MCP server under this name.

    Refused rather than collapsed onto the existing row: the name is what the
    tool loop labels a server's tools with, so silently reusing it would point
    a caller's request at a different endpoint than the one they just
    configured.
    """

    def __init__(self, workspace_id: object, name: object):
        super().__init__(f"Workspace {workspace_id} already has an MCP server named '{name}'")


class McpServerNameTakenError(TenancyConflictError):
    """Another server a workspace of the organization reaches already has this name.

    A workspace reaches its own servers and its organization's under one set of names, since the tool
    loop labels a server's tools by name.
    """

    def __init__(self, name: object):
        super().__init__(f"An MCP server named '{name}' is already available to this organization's workspaces")


class McpServerFoldError(TenancyValidationError):
    """A fold that cannot be: only an organization's server takes the place of workspaces' copies."""


class McpServerIsOrganizationsError(TenancyConflictError):
    """A workspace route was asked to change its organization's server, which the organization defines."""

    def __init__(self, name: object):
        super().__init__(
            f"MCP server '{name}' is your organization's: its owners and admins change it, and this workspace "
            "changes only its own settings on it"
        )


class WorkspaceMcpServerUnsafeUrlError(TenancyValidationError):
    """The URL failed the same SSRF and TLS checks a request-body MCP server faces.

    Carries the reason from `services.url_safety.UnsafeURLError` verbatim: it
    names the host and the range it resolved into, which is what an operator
    needs to fix the entry, and it is the operator's own URL either way (this
    surface is management-gated, not a caller-supplied endpoint).
    """

    def __init__(self, reason: str):
        super().__init__(reason)


class WorkspaceMcpServerLimitReachedError(TenancyValidationError):
    """The workspace already holds as many MCP servers as it may.

    A resolved request opens a session to every server it names, so the cap
    bounds the fan-out one workspace can ask a gateway process for.
    """

    def __init__(self, workspace_id: object, limit: int):
        super().__init__(f"Workspace {workspace_id} already has the maximum of {limit} MCP servers")


class WorkspaceMcpServerCheckBusyError(TenancyError):
    """No connection check could start, because every check slot on this process was taken.

    A 429 rather than a 503: it clears on its own within seconds, and a 5xx
    renders as a generic internal error, hiding the one thing the caller needs
    to know, which is to try again shortly.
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
    """A member reached a bound on how many servers they may ask for.

    A 429: it clears on its own, when a request is answered or the day's count ages out.
    """

    status_code = status.HTTP_429_TOO_MANY_REQUESTS


class ContainerOnManagedCredentialError(TenancyValidationError):
    """A request named provider-side state on a provider account this gateway shares across workspaces."""

    def __init__(self) -> None:
        super().__init__(
            "container cannot be used on this route: it resolves to a provider account this gateway "
            "manages on behalf of many workspaces, and a container, file or skill id addresses state "
            "on that account rather than on your workspace. Attach the file as an input item, or use a "
            "model served by your own provider key."
        )


class McpSignInRequiredError(TenancyForbiddenError):
    """A per-user MCP server the caller may reach, whose user has no connection to it.

    A result of its own and not a missing server: the caller's access rules admitted it, and what is
    absent is the user's sign-in. It names the server and the user, so a caller can offer that sign-in.
    """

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
    """A per-user server was asked to be checked without a sign-in made for the check.

    It holds no token of its own, and a check never borrows anyone's connection, so a check of one
    starts with a sign-in. The message is for the dashboard, which offers that sign-in.
    """

    def __init__(self) -> None:
        super().__init__("Checking a Personal server needs a sign-in. Use Check, which opens one.")


class McpConnectionUnavailableError(TenancyError):
    """A user's connection to a per-user MCP server has an expired token that could not be renewed right now."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self, mcp_server_id: uuid.UUID):
        super().__init__(f"The sign-in to MCP server {mcp_server_id} could not be renewed; try again shortly")
        self.mcp_server_id = mcp_server_id


class McpConnectionNotFoundError(TenancyNotFoundError):
    def __init__(self, mcp_server_id: object):
        super().__init__(f"No connection to MCP server {mcp_server_id}")


class McpConnectionModeError(TenancyConflictError):
    """A sign-in was asked of a server in the other mode: a user's own of a shared one, or the reverse."""

    def __init__(self, mcp_server_id: object, *, mode: str = "shared"):
        super().__init__(
            f"MCP server {mcp_server_id} uses one shared account; members do not sign in to it"
            if mode == "shared"
            else f"MCP server {mcp_server_id} uses each member's own account; it has no shared one"
        )


class McpConnectionSetupError(TenancyValidationError):
    """Per-user sign-in cannot be set up on a server as it is configured, or on this deployment."""


class McpOAuthIssuerChangedError(McpConnectionSetupError):
    """A server's sign-ins now go to another authorization server than the one its saved OAuth client was used with.

    Refused before the client's secret is sent anywhere: a server that names a new authorization
    server could be pointing it at one that collects secrets. A manager approves the move by saving
    the client again.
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


class McpConnectionFlowError(TenancyValidationError):
    """A sign-in could not be finished: its state is unknown, used, expired, or another person's."""


class McpSignInLinkUsedError(McpConnectionFlowError):
    """A sign-in link has already started its sign-in, and each starts one at most."""

    def __init__(self) -> None:
        super().__init__("This sign-in link was already used. Ask again for a new one.")


class McpSignInLinkOtherUserError(TenancyForbiddenError):
    """A sign-in link was opened in the dashboard session of somebody other than the user it was made for."""

    def __init__(self) -> None:
        super().__init__("This sign-in link was made for another user")


class McpSignInLinkNeedsSessionError(TenancyForbiddenError):
    """A sign-in link made for a dashboard account was confirmed in a browser not signed in as that account."""

    def __init__(self) -> None:
        super().__init__("This sign-in link continues only in a dashboard session of the user it was made for")


class WorkspaceMcpServerCheckOriginError(TenancyValidationError):
    """A connection check asked to send a stored server's credential to another URL than that server's own."""

    def __init__(self) -> None:
        super().__init__(
            "A stored server's credential is only sent to that server's own URL. "
            "To test another address, enter a token for it."
        )


class WorkspaceMcpServerTokenRequiredError(TenancyValidationError):
    """An edit gave a server a new URL and would have kept the token stored for the old one.

    The token is write-only, so a manager who was never shown it could otherwise have it sent to an
    address they chose. A new path on the same host counts, since a shared host routes paths to
    different tenants.
    """

    def __init__(self) -> None:
        super().__init__(
            "The stored token was entered for the server's old URL, so it is not sent to a new one. "
            "Enter the token for the new URL, or remove the stored one."
        )


class McpConnectionUpstreamError(TenancyValidationError):
    """The MCP server or its authorization server refused or failed a sign-in step.

    A 4xx and not a 502, so the person signing in is shown what failed: the message is written here
    and never repeats what the remote party sent.
    """


class McpServerDeclarationError(TenancyValidationError):
    """A request's MCP servers cannot be reached as it declared them."""


class RequestMcpServersDisallowedError(McpServerDeclarationError):
    """A request named an MCP server by URL, in a workspace whose ``request_mcp_servers_allowed`` is off."""

    error_code = REQUEST_MCP_SERVERS_DISALLOWED


class McpServerConfigurationError(TenancyError):
    """A workspace's stored MCP servers cannot be used, which is the operator's to fix and not the caller's."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


class CodeExecutionDeclarationError(TenancyValidationError):
    """A request's code execution declaration or container cannot be served as written."""


class CodeExecutionRefusedError(TenancyForbiddenError):
    """A workspace's code execution policy refuses the code execution a request declared."""


class CodeExecutionContainerBusyError(TenancyConflictError):
    """The container a request resumes is serving another request, so a retry can succeed."""


class WebToolDeclarationError(TenancyValidationError):
    """A request's managed web tool declaration cannot be served as written."""


class WebSearchInterceptedError(TenancyForbiddenError):
    """A request asked the provider to run a web search this deployment runs on its own backend."""


class WebToolExecutorPinnedError(TenancyForbiddenError):
    """A request's header asked for a different web tool executor than its workspace pinned."""


class WebAccessRefusedError(Exception):
    """A workspace's web search policy refuses the web access a request declared."""

    error_code: str | None = None

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def workspace_switch_hint(page: str) -> str:
    """Where a workspace turns a tool on, for a refusal its switch caused.

    The switch is the workspace's own, which its owners and admins change, so a caller can act on it.
    """
    return f"An owner or admin of the workspace allows it under Tools > {page} in the dashboard."


class WebAccessNotEnabledError(WebAccessRefusedError):
    """A workspace with web access turned off refuses a request that declares Fetch."""

    error_code = WEB_ACCESS_DISABLED

    def __init__(self) -> None:
        super().__init__(f"web access is not enabled for this workspace. {workspace_switch_hint('Web search')}")


class WebAccessToolNotAuthorizedError(WebAccessRefusedError):
    """A request declared a web tool its workspace's policy does not authorize."""

    def __init__(self) -> None:
        super().__init__("A requested managed web tool is not authorized for this workspace")


class WebSearchNotEnabledError(WebAccessRefusedError):
    """A workspace with web access turned off refuses a request that declares Search alone."""

    error_code = WEB_ACCESS_DISABLED

    def __init__(self) -> None:
        super().__init__(f"web search is not enabled for this workspace. {workspace_switch_hint('Web search')}")


class WebSearchPolicyResolutionFailure(StrEnum):
    """Why a workspace's web search policy could not be resolved.

    A member carries the message a caller sees.
    Its value names the cause, which a caller never sees.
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
    """A workspace's web search policy could not be resolved."""

    def __init__(self, reason: WebSearchPolicyResolutionFailure) -> None:
        super().__init__(reason.message)
        self.message = reason.message
        self.reason = reason


class WorkspaceWebSearchDomainsExcludedError(TenancyForbiddenError):
    """A request's search allow-list shares no domain with its workspace's.

    The two lists are intersected rather than overridden, so this is the empty
    intersection: every domain the request asked for is one the workspace does
    not permit. Refused rather than run, because an empty effective allow-list
    is read as *no* allow-list (an empty list is falsy), which would turn the
    narrowest possible policy into no policy at all.
    """

    def __init__(self) -> None:
        super().__init__("The requested search domains are not permitted for this workspace")


class SandboxToolsUnrunnableError(TenancyValidationError):
    """A code-execution policy's tool list names nothing this deployment serves.

    The list intersects what the sandbox backend offers, so this one resolves to
    an empty set and every request would answer 403. Refused at the write rather
    than stored, because a policy that reads as a refinement and behaves as a
    refusal is the failure the surface exists to prevent, and the operator's only
    signal would be users reporting 403s days later.
    """

    def __init__(self, served: tuple[str, ...]):
        super().__init__(
            "A code-execution tool list must name at least one tool this deployment serves "
            f"({', '.join(served)}). Use enabled=false to refuse the workspace instead."
        )


class SandboxImageNotAllowedError(TenancyValidationError):
    """A workspace code-execution policy named a sandbox image the operator has not curated.

    A 400 rather than a 403: the caller has the role to set the policy, and the
    value they sent is the thing being refused. The message names the allowed
    set, which is not a disclosure worth withholding, because that set is
    already reported on the policy itself so the dashboard can offer it.
    """


class SandboxCredentialRefusedError(TenancyValidationError):
    """A sandbox key write this deployment cannot take: a blank key, or a provider that leases with none."""


class McpSessionsInterruptedError(Exception):
    """A request's MCP sessions were canceled while they opened, by something other than the request."""

    def __init__(self) -> None:
        super().__init__("MCP sessions were canceled before they opened")


class WebSearchKeyNotFoundError(TenancyNotFoundError):
    """No web search or fetch key with this id in the caller's organization."""

    def __init__(self, key_id: object):
        super().__init__(f"Web search key {key_id} not found")


class WebSearchKeyUnknownProviderError(TenancyValidationError):
    """A key named a provider its kind's tool cannot call."""

    def __init__(self, provider: str, known: tuple[str, ...], *, kind: str = "search"):
        super().__init__(f"Unknown web {kind} provider '{provider}'. Use one of: {', '.join(known)}")


class WebSearchKeyIncompleteError(TenancyValidationError):
    """A key lacks the API key or endpoint a key on its provider must carry.

    Without it, a call would take the server's own settings, or run keyless from the server's address.
    """

    def __init__(self, provider: str, missing: str):
        super().__init__(f"A key on {provider} needs {missing}")


class WebSearchKeyOptionsUnreadableError(TenancyValidationError):
    """A masked option was echoed back with nothing stored to keep under it.

    Taken literally, the mask would be stored as the value and sent to the
    provider. Refused so the admin enters the options in full, which is what a
    rotated secret key needs anyway.
    """

    def __init__(self) -> None:
        super().__init__(
            "A masked option keeps the stored value, and there is none that can be read back. "
            "Enter the options in full."
        )


class WebSearchKeySettingRefusedError(TenancyValidationError):
    """A key's ``api_base``, ``options`` or ``fetch_tool`` its provider, its kind or this deployment does not take."""

    def __init__(self, field: str, problem: str):
        super().__init__(f"{field}: {problem}")


class WebSearchKeyCredentialRequiredError(TenancyValidationError):
    """A new ``api_base`` on a key that holds a credential, sent without the credential.

    The next call would send the stored credential to the new host, and an
    organization admin only ever reads a key's ``last4``.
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
    """An archived key cannot be changed, made a default or pinned until it is restored."""

    def __init__(self, key_id: object):
        super().__init__(f"Web search key {key_id} is archived; restore it first")


class WebSearchKeyNotArchivedError(TenancyValidationError):
    """A key in use is archived before it is deleted, so a deletion is never a surprise."""

    def __init__(self, key_id: object):
        super().__init__(f"Web search key {key_id} is not archived; archive it before deleting it")


class WebSearchKeyDefaultConflictError(TenancyConflictError):
    """Another key of the same kind became the organization's default at the same time."""

    def __init__(self, kind: str):
        super().__init__(f"Another web {kind} key became the default at the same time; retry")


class WorkspaceWebSearchKeyOverrideConflictError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A web search key cannot be both pinned and turned off for a workspace")


class SearchToolOptionsUnreadableError(TenancyValidationError):
    """A masked option was echoed back with nothing stored to keep under it.

    Taken literally, the mask would be stored as the value and sent to the
    backend. Refused so the operator enters the options in full, which is what
    a rotated secret key needs anyway.
    """

    def __init__(self) -> None:
        super().__init__(
            "A masked option keeps the stored value, and there is none that can be read back. "
            "Enter the options in full."
        )


class SearchToolRefusedError(TenancyValidationError):
    """A search or fetch instance the instance rules refuse to write or test.

    A 422, the status the same route's request validation answers with.
    """

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT


class SearchToolNotFoundError(TenancyNotFoundError):
    """No configured or stored search or fetch instance has this name."""

    def __init__(self, name: str):
        super().__init__(f"No search or fetch instance '{name}'.")


class StoredSearchToolNotFoundError(TenancyNotFoundError):
    """No stored search or fetch instance has this name.

    The message says when the name is a config-file instance or the built-in
    fetcher, which the API cannot change.
    """


class SearchToolAlreadyStoredError(TenancyConflictError):
    """A create named a stored instance, or collided with a write another create committed first."""


class SearchToolChangedError(TenancyError):
    """An update expected a version of the stored instance other than the one stored."""

    status_code = status.HTTP_412_PRECONDITION_FAILED

    def __init__(self) -> None:
        super().__init__("This search tool was modified since you loaded it; reload and retry.")


class SearchToolKeyUnstorableError(TenancyValidationError):
    """An API key cannot be stored or re-encrypted, because ``OTARI_SECRET_KEY`` is missing or invalid.

    Its message is the secret box's own, which carries no key material.
    """


class SearchToolMisconfiguredError(TenancyValidationError):
    """A search instance nothing can run as it stands, such as a ``searxng`` one with no address to search."""

    def __init__(self, name: str, problem: str | None = None):
        super().__init__(problem or f"Search tool '{name}' is not configured correctly.")


class SearchToolSelectionError(TenancyValidationError):
    """A direct search that names no search instance it can run on (contract C6).

    No instance exists, a name matches none, or no name is given while several
    exist and no default names one.
    """


class DirectToolFailedError(TenancyError):
    """The provider failed a direct tool call, or could not be reached.

    ``message`` is the provider's own account, for the usage row and the log
    only, since it can quote the upstream body. ``headers`` carry the failure's
    safe fields for the caller (decision 67), and ``upstream_status`` is the
    provider's HTTP status when it gave one. ``internal`` marks a failure the
    gateway's side raised rather than the provider's answer, such as an
    unexpected exception in the fetcher or a missing credential.
    """

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(
        self, message: str, *, headers: dict[str, str], upstream_status: int | None, internal: bool = False
    ) -> None:
        super().__init__(message)
        self.headers = headers
        self.upstream_status = upstream_status
        self.internal = internal


class DirectSearchFailedError(DirectToolFailedError):
    """The provider failed a direct search, or could not be reached."""


class DirectFetchFailedError(DirectToolFailedError):
    """The provider failed a direct fetch, or could not be reached; the built-in fetcher counts as one."""


class DirectFetchNotEnabledError(TenancyValidationError):
    """A direct fetch on a deployment whose ``web_fetch_enabled`` is off: the switch covers every page it fetches."""

    def __init__(self) -> None:
        super().__init__(
            "Web fetch is disabled on this gateway, so POST /api/v1/fetch is not served. "
            "Set web_fetch_enabled: true in config.yml, or OTARI_WEB_FETCH_ENABLED=true, to serve it."
        )


class DirectFetchUrlRefusedError(TenancyValidationError):
    """A direct fetch of a URL the gateway's own checks refuse: not a public http or https URL, or a private address.

    A host that does not resolve, or resolves to a private address, is refused the same way.
    """

    def __init__(self) -> None:
        super().__init__(
            "The URL cannot be fetched: it is not a valid public http or https URL, "
            "its host cannot be resolved, or it names a private address."
        )


class DirectFetchDomainRefusedError(TenancyForbiddenError):
    """A direct fetch of a URL the workspace's domain policy disallows, asked for or found after a redirect."""

    def __init__(self) -> None:
        super().__init__("The URL is disallowed by this workspace's web access policy.")


class DirectToolCallError(TenancyError):
    """A direct tool call that ended without a result, as its caller is answered.

    ``message`` is the detail the caller gets, ``status_code`` the status, and
    ``headers`` what the answer carries besides: an error code, or a provider
    failure's safe fields.
    """

    def __init__(self, message: str, *, status_code: int, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers


class FundsCheckFailedError(Exception):
    """The billing port could not say whether an organization's funds cover a call; ``description`` is for the log."""

    def __init__(self, description: str) -> None:
        super().__init__(description)
        self.description = description


class GatewayToolPricingRequiredError(TenancyError):
    """A request refused because ``require_pricing`` is on and no pricing row prices a gateway-run tool it uses.

    ``message`` names the tool and the row to add.
    """

    status_code = status.HTTP_402_PAYMENT_REQUIRED
    error_code: str = PRICING_REQUIRED


class WebSearchOptionRefusedError(TenancyValidationError):
    """A request's ``provider_options`` key the provider serving it does not take from a request.

    The provider's schema does not know the key or refuses its value, or marks
    the key operator-only. A 400 on either door (design G).
    """

    def __init__(self, key: str, problem: str):
        super().__init__(f"provider_options: {problem}.")
        self.key = key


class WebSearchCredentialRefusedError(TenancyError):
    """A workspace's search or fetch credential its provider cannot be called with as it is.

    One without a key or base URL its provider needs, which the library would
    fill from the server's own settings, so the deployment's key or endpoint
    would serve the tenant; or one without the key a provider with an address of
    its own takes, whose calls would run keyless from the deployment's address.
    A 502: the fault is in a stored
    credential, not in the request.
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
    """An uploaded MCP server logo is not a PNG the gateway can read, or the tile is not one of the choices."""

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
