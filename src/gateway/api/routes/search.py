from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request, Response

from gateway.api.deps import DirectToolServiceDep, verify_api_key_or_master_key
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import DIRECT_TOOL_COST_HEADERS, answer_direct_tool_call
from gateway.models.api_keys import APIKey
from gateway.schemas.tools import SearchRequest, SearchResponse
from gateway.types.key_scope import KeyScope

router = APIRouter(tags=["search"])

SEARCH_ENDPOINT = "/v1/search"


@router.post(
    "/search",
    responses={200: {"headers": DIRECT_TOOL_COST_HEADERS}},
    openapi_extra=key_scope(KeyScope.WEB_SEARCH),
)
async def create_search(
    raw_request: Request,
    response: Response,
    request: SearchRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    service: DirectToolServiceDep,
) -> SearchResponse:
    """Run a search against a configured search tool.

    The tool is taken from ``search_tool_name``, which may be omitted when the
    deployment's ``web_search_default_tool`` names one, or when exactly one
    tool is configured. Such a call runs on the workspace's organization search
    key when it has one. A deployment with no search tool serves the backend its
    legacy search settings describe, named after its provider.

    Authentication modes:
    - Master key: the ``user`` field is required and may name any existing user.
    - API key: usage and spend bind to the key's own user. A ``user`` field
      naming a different user is rejected with 403 (or ignored, when the key's
      own ``reject_user_mismatch`` is false, or the deployment-wide setting is
      disabled and the key does not override it); it is never billed to that
      user.
    - Service key: a ``user`` field names one of the key owner's end users,
      created on first use on the budget ``Otari-End-User-Budget`` names (or
      the key's default), and is billed and rate limited as that end user, as
      on chat completions.
    """
    return await _dispatch_search(
        raw_request=raw_request,
        response=response,
        request=request,
        tool_name=request.search_tool_name,
        auth_result=auth_result,
        service=service,
    )


@router.post(
    "/search/{search_tool_name}",
    responses={200: {"headers": DIRECT_TOOL_COST_HEADERS}},
    openapi_extra=key_scope(KeyScope.WEB_SEARCH),
)
async def create_search_for_tool(
    raw_request: Request,
    response: Response,
    request: SearchRequest,
    search_tool_name: Annotated[str, Path(description="Configured search tool to run against")],
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    service: DirectToolServiceDep,
) -> SearchResponse:
    """Run a search against the search tool named in the path.

    Identical to ``POST /api/v1/search`` except that the path names the tool, which
    is the form LiteLLM clients use. Any ``search_tool_name`` in the body is
    ignored.

    Authentication modes:
    - Master key: the ``user`` field is required and may name any existing user.
    - API key: usage and spend bind to the key's own user. A ``user`` field
      naming a different user is rejected with 403 (or ignored, when the key's
      own ``reject_user_mismatch`` is false, or the deployment-wide setting is
      disabled and the key does not override it); it is never billed to that
      user.
    - Service key: a ``user`` field names one of the key owner's end users,
      created on first use on the budget ``Otari-End-User-Budget`` names (or
      the key's default), and is billed and rate limited as that end user, as
      on chat completions.
    """
    return await _dispatch_search(
        raw_request=raw_request,
        response=response,
        request=request,
        tool_name=search_tool_name,
        auth_result=auth_result,
        service=service,
    )


async def _dispatch_search(
    *,
    raw_request: Request,
    response: Response,
    request: SearchRequest,
    tool_name: str | None,
    auth_result: tuple[APIKey | None, bool],
    service: DirectToolServiceDep,
) -> SearchResponse:
    return await answer_direct_tool_call(
        raw_request,
        response,
        auth_result=auth_result,
        user=request.user,
        run=lambda caller: service.search(request, caller=caller, tool_name=tool_name, endpoint=SEARCH_ENDPOINT),
    )
