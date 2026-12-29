"""What re-indexing a store asks of the calling key: through the embeddings route's own scaffold, stopped short of
the provider.

``run_passthrough`` refuses here exactly what it will refuse the workers later: a model the key may not use, a
country, a missing price, a dollar or token budget the whole run does not fit in. A request limit is asked for one call
only, since how many the run will make is not known yet. The hold it takes for the whole run is given back at
once, since each embedding call of the run takes its own.
"""

from collections.abc import Callable
from decimal import Decimal
from functools import partial
from typing import NoReturn

from any_llm.exceptions import AnyLLMError
from fastapi import HTTPException, Request, Response, status

from gateway.api.deps import PortSessionDep, key_outside_budgets
from gateway.api.routes._passthrough import run_passthrough
from gateway.api.routes.embeddings import USAGE_ENDPOINT, refuse_non_embedding
from gateway.core.config import GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.pricing import ModelPricing
from gateway.schemas.vector_stores import tokens_of
from gateway.services.budgets import ZERO, BudgetService, estimate_cost
from gateway.services.catalog import EMBEDDING
from gateway.services.inference import EMBEDDINGS_BILLING
from gateway.services.log_writer import LogWriter
from gateway.services.model_access import resolve_request_allowlist
from gateway.services.pricing import can_price
from gateway.services.pricing_service import model_context_window
from gateway.services.provider_kwargs import ResolvedProvider, resolve_provider_selector
from gateway.services.providers import load_request_provider_filter
from gateway.services.vector_stores import EmbeddingPrice, ReachedModel
from gateway.services.workspace_scope import organization_for_workspace_id


class _Admitted(HTTPException):
    """An HTTPException, so ``run_passthrough`` gives the hold back and records no call."""

    def __init__(self) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "Nothing is sent.")


async def _send_nothing(_resolved: ResolvedProvider) -> NoReturn:
    raise _Admitted


class PassthroughReindexPayments:
    def __init__(
        self,
        *,
        raw_request: Request,
        response: Response,
        api_key: APIKey,
        db: PortSessionDep,
        config: GatewayConfig,
        log_writer: LogWriter,
        budgets: BudgetService,
    ) -> None:
        self._raw_request = raw_request
        self._response = response
        self._api_key = api_key
        self._db = db
        self._config = config
        self._log_writer = log_writer
        self._budgets = budgets

    async def reached(self, model: str) -> ReachedModel | None:
        # As ``run_passthrough`` resolves it, so that this is the offering the calls are billed for.
        workspace_id = self._api_key.workspace_id
        organization_id = await organization_for_workspace_id(self._db, workspace_id)
        await load_request_provider_filter(self._db, organization_id, workspace_id)
        try:
            resolved = resolve_provider_selector(
                self._config,
                model,
                self._api_key.user_id,
                workspace_id=workspace_id,
                capability=EMBEDDING,
                allowlist=await resolve_request_allowlist(self._db, self._api_key),
            )
        except (ValueError, AnyLLMError):
            return None
        return ReachedModel(
            target=f"{resolved.instance}:{resolved.model}",
            text_limit=model_context_window(resolved.provider.value, resolved.model),
        )

    async def admit(self, model: str, *, text_bytes: int) -> EmbeddingPrice:
        return await self._ask(self._api_key, model, text_bytes)

    async def price(self, model: str, *, text_bytes: int) -> EmbeddingPrice:
        return await self._ask(key_outside_budgets(self._api_key), model, text_bytes, check_funds=False)

    async def _ask(self, api_key: APIKey, model: str, text_bytes: int, *, check_funds: bool = True) -> EmbeddingPrice:
        costs: list[Decimal | None] = []
        try:
            await run_passthrough(
                endpoint=USAGE_ENDPOINT,
                raw_request=self._raw_request,
                response=self._response,
                auth_result=(api_key, False),
                db=self._db,
                config=self._config,
                log_writer=self._log_writer,
                model=model,
                user=None,
                budgets=self._budgets,
                call_provider=_send_nothing,
                refuse_model=partial(refuse_non_embedding, model),
                estimate=_noting(costs, text_bytes),
                enforce_require_pricing=True,
                billing=EMBEDDINGS_BILLING,
                capability=EMBEDDING,
                estimated_tokens=tokens_of(text_bytes),
                check_funds=check_funds,
            )
        except _Admitted:
            pass
        # Priced again once a hosted provider's own rate is known, so the last one is what a call will cost.
        return EmbeddingPrice(cost_usd=costs[-1] if costs else None)


def _noting(costs: list[Decimal | None], text_bytes: int) -> Callable[[ModelPricing | None], Decimal]:
    def estimate(pricing: ModelPricing | None) -> Decimal:
        cost = estimate_cost(pricing, prompt_chars=text_bytes, max_output_tokens=None, default_output_tokens=0)
        priced = can_price(pricing, meter=EMBEDDINGS_BILLING.meter, reports_tokens=EMBEDDINGS_BILLING.reports_tokens)
        costs.append(cost if priced else None)
        return cost if priced else ZERO

    return estimate
