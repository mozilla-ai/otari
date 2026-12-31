from decimal import Decimal
from typing import Annotated, Any

from any_llm import amoderation
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import BudgetServiceDep, get_config, get_db, get_log_writer, verify_api_key_or_master_key
from gateway.api.error_body import answers_in_openai_errors
from gateway.api.key_scopes import key_scope
from gateway.api.routes._passthrough import run_passthrough
from gateway.core.config import GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.pricing import ModelPricing
from gateway.services.budgets import count_estimate
from gateway.services.inference import MODERATION_BILLING
from gateway.services.log_writer import LogWriter
from gateway.services.provider_kwargs import ResolvedProvider
from gateway.types.key_scope import KeyScope
from gateway.types.moderation import ModerationResponse

# Locked phrasing, cross-SDK error contract. Do not reword.
UNSUPPORTED_MODERATION_SUBSTRING = "does not support moderation"

router = APIRouter(tags=["moderations"])

USAGE_ENDPOINT = "/v1/moderations"


class ModerationRequest(BaseModel):
    """OpenAI-compatible moderation request."""

    model: str
    input: str | list[str] | list[dict[str, Any]] = Field(
        description="Text, list of texts, or list of content-part dicts to moderate",
    )
    user: str | None = None


def _map_unsupported_moderation(e: Exception) -> HTTPException | None:
    if isinstance(e, NotImplementedError) and UNSUPPORTED_MODERATION_SUBSTRING in str(e):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    return None


@router.post("/moderations", response_model=ModerationResponse, openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
@answers_in_openai_errors
async def create_moderation(
    raw_request: Request,
    response: Response,
    request: ModerationRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    budgets: BudgetServiceDep,
    include_raw: Annotated[bool, Query()] = False,
) -> ModerationResponse:
    """OpenAI-compatible moderations endpoint.

    Authentication modes:
    - Master key: the ``user`` field is required and may name any existing user.
    - API key: usage and spend bind to the key's own user; a ``user`` naming a
      different user is rejected with 403, or ignored when ``reject_user_mismatch`` is off.
    - Service key: a ``user`` other than the key's own names one of its end users.
    """

    # Moderations is exempt from require_pricing: a free rate settles at $0, a per-request rate
    # bills one request, a token rate prices nothing.
    def estimate(pricing: ModelPricing | None) -> Decimal:
        return count_estimate(pricing, meter="requests", count=1)

    async def call_provider(resolved: ResolvedProvider) -> ModerationResponse:
        moderation_kwargs: dict[str, Any] = {
            "model": resolved.model,
            "input": request.input,
            "provider": resolved.provider,
            "include_raw": include_raw,
            **resolved.kwargs,
        }
        return await amoderation(**moderation_kwargs)

    outcome = await run_passthrough(
        endpoint=USAGE_ENDPOINT,
        raw_request=raw_request,
        response=response,
        auth_result=auth_result,
        db=db,
        config=config,
        log_writer=log_writer,
        model=request.model,
        user=request.user,
        budgets=budgets,
        call_provider=call_provider,
        request_params=request.model_fields_set,
        estimate=estimate,
        billing=MODERATION_BILLING,
        map_provider_error=_map_unsupported_moderation,
    )
    return outcome.result
