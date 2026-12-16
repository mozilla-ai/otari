"""OpenAI-compatible embeddings endpoint."""

from collections.abc import Callable
from decimal import Decimal
from functools import partial
from typing import Annotated, Any

from any_llm import aembedding
from any_llm.types.completion import CreateEmbeddingResponse
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    BudgetServiceDep,
    get_config,
    get_db,
    get_log_writer,
    verify_api_key_or_master_key,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._passthrough import run_passthrough
from gateway.api.routes._pipeline import record_inline_cost_settlement
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import WRONG_MODEL_TYPE, error_headers
from gateway.models.api_keys import APIKey
from gateway.models.pricing import ModelPricing
from gateway.schemas.inference import EmbeddingResponse
from gateway.services.budgets import estimate_cost
from gateway.services.catalog import not_embedding_detail
from gateway.services.inference import EMBEDDINGS_BILLING, InferenceService
from gateway.services.log_writer import LogWriter
from gateway.services.provider_kwargs import ResolvedProvider
from gateway.types.key_scope import KeyScope

router = APIRouter(tags=["embeddings"])

# See chat.USAGE_ENDPOINT.
USAGE_ENDPOINT = "/v1/embeddings"


class EmbeddingRequest(BaseModel):
    """OpenAI-compatible embedding request."""

    model: str
    input: str | list[str] = Field(description="Input text to embed")
    user: str | None = None
    encoding_format: str | None = None
    dimensions: int | None = None
    input_type: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "What the input will be used for, for providers whose embedding depends on it: "
            "Cohere (`search_document`, `search_query`, `classification`, `clustering`, `image`) "
            "and Voyage (`query`, `document`). The provider validates the value. Any other provider "
            "answers 400, rather than embedding the input as if the field were absent."
        ),
    )


def embedding_estimate(inputs: str | list[str]) -> Callable[[ModelPricing | None], Decimal]:
    """The reservation estimate of embedding ``inputs``: only the prompt costs, since nothing is generated."""
    prompt_chars = sum(len(s) for s in inputs) if isinstance(inputs, list) else len(inputs)

    def estimate(pricing: ModelPricing | None) -> Decimal:
        return estimate_cost(pricing, prompt_chars=prompt_chars, max_output_tokens=None, default_output_tokens=0)

    return estimate


def refuse_non_embedding(selector: str, resolved: ResolvedProvider) -> HTTPException | None:
    """The 400 for a selector that resolved to a model the catalog says does not embed, or None."""
    wrong_type = not_embedding_detail(resolved.instance, resolved.model, selector)
    if wrong_type is None:
        return None
    return HTTPException(status.HTTP_400_BAD_REQUEST, detail=wrong_type, headers=error_headers(WRONG_MODEL_TYPE))


async def call_embedding_provider(
    resolved: ResolvedProvider,
    *,
    selector: str,
    inputs: str | list[str],
    encoding_format: str | None = None,
    dimensions: int | None = None,
    input_type: str | None = None,
) -> CreateEmbeddingResponse:
    """Embed ``inputs`` on the resolved provider through any-llm."""
    embedding_kwargs: dict[str, Any] = {
        "model": resolved.model,
        "inputs": inputs,
        "provider": resolved.provider,
        **resolved.kwargs,
    }
    if encoding_format is not None:
        embedding_kwargs["encoding_format"] = encoding_format
    if dimensions is not None:
        embedding_kwargs["dimensions"] = dimensions
    embedding_kwargs.update(
        InferenceService.embedding_provider_options(resolved.provider, selector=selector, input_type=input_type)
    )
    return await aembedding(**embedding_kwargs)


@router.post("/embeddings", openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
async def create_embedding(
    raw_request: Request,
    response: Response,
    request: EmbeddingRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    budgets: BudgetServiceDep,
) -> EmbeddingResponse:
    """OpenAI-compatible embeddings endpoint.

    Authentication modes:
    - Master key + user field: Use specified user (must exist)
    - API key + user field: Use specified user (must exist)
    - API key without user field: Use the shared "default" user

    A priced response carries its cost on `usage` as `cost_usd` (a six-decimal
    USD string) and `pricing_source`, as a chat completion does; an unpriced one
    carries neither.
    """
    call_provider = partial(
        call_embedding_provider,
        selector=request.model,
        inputs=request.input,
        encoding_format=request.encoding_format,
        dimensions=request.dimensions,
        input_type=request.input_type,
    )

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
        refuse_model=partial(refuse_non_embedding, request.model),
        request_params=request.model_fields_set,
        estimate=embedding_estimate(request.input),
        enforce_require_pricing=True,
        billing=EMBEDDINGS_BILLING,
    )
    body = InferenceService.embeddings_response(outcome.result, pricing=outcome.pricing, cost=outcome.cost)
    if outcome.cost is not None and outcome.pricing is not None:
        record_inline_cost_settlement("attached" if body.usage is not None else "unattached")
    return body
