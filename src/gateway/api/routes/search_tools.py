"""Search tool URLs get structural validation, not the deny-private SSRF gate, because SearXNG often
sits on a private address.
"""

import uuid
from collections.abc import Mapping
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Query, Request, status

from gateway.api.deps import (
    SearchCatalogCallerDep,
    SearchToolServiceDep,
    SearchToolTesterDep,
    WebProviderClientDep,
    catalog_reader_operates_deployment,
    catalog_reader_organization,
    get_config,
    require_deployment_operator,
    verify_catalog_reader,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import database_error
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.settings.tools import MAX_LIST_SEARCH_TOOLS, ToolInstance, ToolKind
from gateway.inflight import track_request
from gateway.schemas.tools import (
    CreatedSearchToolSchema,
    CreateSearchToolRequest,
    ReencryptSearchToolsResponse,
    SearchProviderSchema,
    SearchToolCatalogResponse,
    SearchToolsResponse,
    SearchToolTestRequest,
    SearchToolTestResponse,
    StoredSearchToolSchema,
    StoredSearchToolTestRequest,
    UpdateSearchToolRequest,
)
from gateway.services.tools import check_test_input, run_connection_test, search_provider_catalog

router = APIRouter(
    prefix="/search-tools",
    tags=["search-tools"],
    dependencies=[Depends(require_deployment_operator)],
)
catalog_router = APIRouter(
    prefix="/search-tools",
    tags=["search-tools"],
    dependencies=[Depends(verify_catalog_reader)],
)


@catalog_router.get("/providers", openapi_extra=key_scope(None))
async def list_search_providers(
    config: Annotated[GatewayConfig, Depends(get_config)],
    operates: Annotated[bool, Depends(catalog_reader_operates_deployment)],
    kind: Annotated[
        ToolKind, Query(description="Which providers to list: search providers (the default) or fetch providers.")
    ] = "search",
) -> list[SearchProviderSchema]:
    """List the providers a search or fetch tool may name, for the add-tool form.

    The list comes from the metadata any-search and any-fetch publish, so a
    provider either library adds appears with no change to the gateway. Reports
    per provider whether an API key is required, what endpoint a tool inherits
    when it declares none, and the native options a tool may set. Providers that
    exist only for tests are left out, and so is the fetch provider ``builtin``,
    which only the implicit ``builtin_fetch`` tool uses.

    What belongs to this deployment rather than to the libraries, its own tools
    on each provider and an endpoint a tool inherits from its settings, is
    shown only to a caller who operates the deployment: the tool settings
    reader withholds the same from anyone else.
    """
    return search_provider_catalog(config, kind, operates=operates)


@catalog_router.get("/catalog", openapi_extra=key_scope(None))
async def list_search_tool_catalog(
    service: SearchToolServiceDep,
    organization_id: Annotated[uuid.UUID | None, Depends(catalog_reader_organization)],
    caller: SearchCatalogCallerDep,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> SearchToolCatalogResponse:
    """List the search tools a direct search may name, with what one search costs the caller.

    Each entry is a tool ``POST /api/v1/search/{tool}`` serves, with its
    provider, a display name, its price per search for the caller's
    organization, and whether it is the deployment's default. Tools a direct
    search cannot run on are left out, and no key, endpoint or option is
    returned.

    Called with an API key, a tool the key's ``allowed_tools`` does not grant is
    left out, and the list is empty when its workspace does not allow web
    search; ``GET /api/v1/tools`` says why. A master key or a dashboard session
    gets the deployment's list.
    """
    try:
        return await service.catalog(organization_id, caller, skip=skip, limit=limit)
    except DATABASE_ERRORS as exc:
        raise database_error("list the search tool catalog", exc) from None


@router.get("")
async def list_all_search_tools(
    service: SearchToolServiceDep,
    kind: Annotated[ToolKind, Query(description="Which instances to list: 'search' (the default) or 'fetch'.")] = (
        "search"
    ),
    *,
    skip: Annotated[int, Query(ge=0, le=2**31 - 1, description="Number of stored tools to skip")] = 0,
    limit: Annotated[
        int, Query(ge=1, le=MAX_LIST_SEARCH_TOOLS, description="Maximum number of stored tools per page")
    ] = MAX_LIST_SEARCH_TOOLS,
) -> SearchToolsResponse:
    """List search tool instances, or fetch tool instances with ``?kind=fetch``.

    ``stored`` contains editable rows for the requested kind in ascending name order.
    When ``has_more`` is true, add the number of returned stored rows to ``skip`` to
    request the next page. ``stored_total`` counts stored rows across all pages.
    ``config`` contains all config-file entries for the requested kind, with
    ``builtin_fetch`` first for fetch. An entry is marked ``shadowed`` when a stored
    tool of the same kind and name takes precedence, even if it is on another page.
    For API keys, the response exposes only ``last4``.
    """
    try:
        return await service.list_tools(kind, skip=skip, limit=limit)
    except DATABASE_ERRORS as exc:
        raise database_error("list stored search tools", exc) from None


@router.post("/reencrypt")
async def reencrypt_stored_search_tool_keys(service: SearchToolServiceDep) -> ReencryptSearchToolsResponse:
    """Re-encrypt stored search-tool keys with the primary OTARI_SECRET_KEY.

    Part of the ``OTARI_SECRET_KEY`` rotation procedure; run it alongside
    ``POST /api/v1/hosted-providers/reencrypt`` and
    ``POST /api/v1/organization-provider-keys/reencrypt``. Rows that cannot be
    decrypted are left untouched and must be recovered by replacing the affected
    tool's key.
    """
    try:
        return await service.reencrypt()
    except DATABASE_ERRORS as exc:
        raise database_error("reencrypt stored search tool keys", exc) from None


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_search_tool(
    request: CreateSearchToolRequest, service: SearchToolServiceDep
) -> CreatedSearchToolSchema:
    """Add a search or fetch instance at runtime. Storing an API key requires OTARI_SECRET_KEY.

    Creating a second search instance, while the first is the in-loop default
    only because it is the only one, first sets ``web_search_default_tool`` to
    the first in the same commit, and says so in the response, so that adding
    an instance never turns in-loop search off. That runtime value wins over the
    configuration file until it is cleared.
    """
    try:
        return await service.create(request)
    except DATABASE_ERRORS as exc:
        raise database_error("create search tool", exc) from None


@router.patch("/{name}")
async def update_search_tool(
    name: str, request: UpdateSearchToolRequest, service: SearchToolServiceDep
) -> StoredSearchToolSchema:
    """Update a stored search or fetch instance. Omitted fields are left as-is; an explicit ``null`` clears them.

    ``api_key`` follows the same rule: omit it to keep the stored key, send a new
    one to rotate, or send ``null`` to clear it (a keyless SearXNG backend). The
    row is locked ``FOR UPDATE`` so the ``expected_updated_at`` check and the
    write it guards are atomic. The tool as it will be after the update is
    validated, so a change that would leave it unusable (clearing the key of a
    provider that needs one) is refused rather than stored. Its options are
    checked against the provider's when the update sets them or changes the
    provider, and ``fetch_tool`` when the update sets it, so rotating the key of
    an instance stored before those rules never trips on them. ``kind`` cannot
    change, so an instance never moves between the search and fetch maps.
    """
    try:
        return await service.update(name, request)
    except DATABASE_ERRORS as exc:
        raise database_error("update search tool", exc) from None


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_stored_search_tool(name: str, service: SearchToolServiceDep) -> None:
    """Delete a stored search or fetch instance. A config-file one, or ``builtin_fetch``, cannot be deleted here."""
    try:
        await service.delete(name)
    except DATABASE_ERRORS as exc:
        raise database_error("delete stored search tool", exc) from None


TEST_ENDPOINT = f"{API_ROOT}/search-tools/test"


async def _dispatch_test(
    raw_request: Request,
    config: GatewayConfig,
    instance: ToolInstance,
    entry: Mapping[str, Any],
    *,
    query: str | None,
    url: str | None,
    client: httpx.AsyncClient,
) -> SearchToolTestResponse:
    check_test_input(instance, query=query, url=url)
    track_request(raw_request, endpoint=TEST_ENDPOINT, model=instance.name, provider=instance.provider)
    return await run_connection_test(config, instance, entry, query=query, url=url, client=client)


@router.post("/test")
async def test_unsaved_search_tool(
    request: SearchToolTestRequest,
    raw_request: Request,
    service: SearchToolTesterDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    web_provider_client: WebProviderClientDep,
) -> SearchToolTestResponse:
    """Test an instance before saving it, with one search or one fetch.

    Takes the create request's fields, held to the create's checks against the
    instances this worker has loaded, plus ``query`` for a search instance or
    ``url`` for a fetch instance. Answers whether the provider answered without
    an error, the error's tag when it did not, and how many hits or characters
    came back, never the results or the page.
    """
    instance, entry = service.unsaved_instance_to_test(request)
    return await _dispatch_test(
        raw_request, config, instance, entry, query=request.query, url=request.url, client=web_provider_client
    )


@router.post("/{name}/test")
async def test_search_tool(
    name: str,
    request: StoredSearchToolTestRequest,
    raw_request: Request,
    service: SearchToolTesterDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    web_provider_client: WebProviderClientDep,
) -> SearchToolTestResponse:
    """Test a configured or stored instance with one search or one fetch.

    Takes ``query`` for a search instance or ``url`` for a fetch instance, and
    answers as ``POST /search-tools/test`` does. ``builtin_fetch``, the built-in
    fetcher, fetches as a fetch tool call does, with no domain policy.
    """
    instance, entry = await service.instance_to_test(name)
    return await _dispatch_test(
        raw_request, config, instance, entry, query=request.query, url=request.url, client=web_provider_client
    )
