"""What re-indexing a store asks of the calling key: through the embeddings route's own scaffold, stopped short of
the provider.

``run_passthrough`` refuses here exactly what it will refuse the workers later: a model the key may not use, a
country, a missing price, a dollar or token budget the whole run does not fit in. A request limit is asked for one call
only, since how many the run will make is not known yet. The hold it takes for the whole run is given back at
once, since each embedding call of the run takes its own.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from decimal import Decimal
from functools import partial
from typing import NoReturn
from uuid import uuid4

from any_llm.exceptions import AnyLLMError
from fastapi import HTTPException, Request, Response, status

from gateway.api.deps import PortSessionDep, key_kept, key_outside_budgets
from gateway.api.routes._passthrough import StoppedBeforeSendingError, admit_passthrough, run_passthrough
from gateway.api.routes.embeddings import USAGE_ENDPOINT, refuse_non_embedding
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import (
    BUDGET_EXCEEDED,
    INSUFFICIENT_FUNDS,
    INVALID_REQUEST,
    PROVIDER_ERROR,
    USER_BLOCKED,
    USER_NOT_FOUND,
    error_code_of,
)
from gateway.core.run_to_completion import run_to_completion
from gateway.core.unit_of_work import UnitOfWork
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
from gateway.services.vector_stores import EmbeddingPrice, ModelRefusal, ReachedModel
from gateway.services.workspace_scope import organization_for_workspace_id


class _InterruptedError(HTTPException):
    """What stopped a check made while others hold, as an HTTPException since anything else
    would count as a failed call to the provider of each model that holds.
    """

    def __init__(self, cause: BaseException) -> None:
        super().__init__(status.HTTP_503_SERVICE_UNAVAILABLE, "The budget check was interrupted.")
        self.cause = cause


# These are about the key or its money, not about the model it asked for.
_WHOLE_SET_CODES = frozenset({BUDGET_EXCEEDED, INSUFFICIENT_FUNDS, USER_BLOCKED, USER_NOT_FOUND})
_WHOLE_SET_STATUSES = frozenset({status.HTTP_429_TOO_MANY_REQUESTS, status.HTTP_503_SERVICE_UNAVAILABLE})


async def _send_nothing(_resolved: ResolvedProvider) -> NoReturn:
    raise StoppedBeforeSendingError


class PassthroughReindexPayments:
    def __init__(
        self,
        *,
        raw_request: Request,
        response: Response,
        api_key: APIKey,
        db: PortSessionDep,
        uow: UnitOfWork,
        config: GatewayConfig,
        log_writer: LogWriter,
        budgets: BudgetService,
    ) -> None:
        self._raw_request = raw_request
        self._response = response
        # Asked again between steps of the caller, and a rollback of one expires what the session loaded.
        self._api_key = key_kept(api_key)
        self._db = db
        self._uow = uow
        self._config = config
        self._log_writer = log_writer
        self._budgets = budgets
        self._request_counted = False

    async def count_request(self) -> None:
        await admit_passthrough(raw_request=self._raw_request, response=self._response, api_key=self._api_key)
        self._request_counted = True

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

    async def admit_all(self, texts: Mapping[str, int | None]) -> dict[str, ModelRefusal]:
        refused: dict[str, ModelRefusal] = {}
        # A budget is asked before the model is checked, so a model refused for itself is left out first.
        for model, text_bytes in texts.items():
            try:
                price = await self._ask(key_outside_budgets(self._api_key), model, 0, check_funds=False)
                if text_bytes is not None and price.cost_usd is None:
                    # Whether a price is required is only asked of a key inside its budgets.
                    await self._ask(self._api_key, model, 0)
            except HTTPException as exc:
                refused[model] = _refusal_of(exc)
        held = [(model, size) for model, size in texts.items() if size is not None and model not in refused]
        if held:
            try:
                await self._hold_all(held)
            except _InterruptedError as exc:
                raise exc.cause from None
        return refused

    async def admit_again(self, model: str, texts: Mapping[str, int | None]) -> EmbeddingPrice | ModelRefusal:
        try:
            price = await self._ask(
                key_outside_budgets(self._api_key),
                model,
                texts[model] or 0,
                check_funds=False,
            )
            held = [(name, size) for name, size in texts.items() if size is not None]
            if held:
                await self._hold_all(held)
        except Exception as exc:
            # The caller goes on to other stores on this session, and a refusal does not tell of a give-back that
            # failed.
            await self._uow.abandon()
            if isinstance(exc, _InterruptedError):
                raise exc.cause from None
            if isinstance(exc, HTTPException):
                return _as_refusal(exc)
            raise
        return price

    async def _hold_all(self, texts: Sequence[tuple[str, int]], *, within: str | None = None) -> None:
        """Each model asks while the holds of those before it stand, so the last one passes only if all fit. Together
        they count as one request.
        """
        (model, text_bytes), *others = texts

        async def ask_the_others(_resolved: ResolvedProvider) -> NoReturn:
            if others:
                try:
                    await self._hold_all(others, within=within or str(uuid4()))
                except (Exception, asyncio.CancelledError) as exc:
                    # The holds are given back on this same session, which a failed statement leaves unusable. A
                    # refusal does not tell: a failed give-back of its own is only logged.
                    try:
                        await run_to_completion(self._uow.abandon())
                    except asyncio.CancelledError as cancelled:
                        raise _InterruptedError(cancelled) from exc
                    if isinstance(exc, HTTPException):
                        raise
                    raise _InterruptedError(exc) from exc
            raise StoppedBeforeSendingError

        await self._ask(
            self._api_key,
            model,
            text_bytes,
            call_provider=ask_the_others,
            within=within,
        )

    async def _ask(
        self,
        api_key: APIKey,
        model: str,
        text_bytes: int,
        *,
        check_funds: bool = True,
        call_provider: Callable[[ResolvedProvider], Awaitable[NoReturn]] = _send_nothing,
        within: str | None = None,
    ) -> EmbeddingPrice:
        costs: list[Decimal | None] = []
        # One request may ask more than once. The first counts for them all, whatever comes of it.
        counted, self._request_counted = self._request_counted, True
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
                call_provider=call_provider,
                refuse_model=partial(refuse_non_embedding, model),
                estimate=_noting(costs, text_bytes),
                enforce_require_pricing=True,
                billing=EMBEDDINGS_BILLING,
                capability=EMBEDDING,
                estimated_tokens=tokens_of(text_bytes),
                check_funds=check_funds,
                rate_limit_checked=counted,
                within_request=within,
            )
        except StoppedBeforeSendingError:
            pass
        # Priced again once a hosted provider's own rate is known, so the last one is what a call will cost.
        return EmbeddingPrice(cost_usd=costs[-1] if costs else None)


def _refusal_of(exc: HTTPException) -> ModelRefusal:
    if error_code_of(exc.headers) in _WHOLE_SET_CODES or exc.status_code in _WHOLE_SET_STATUSES:
        raise exc
    return _as_refusal(exc)


def _as_refusal(exc: HTTPException) -> ModelRefusal:
    passes = exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    default = INVALID_REQUEST
    if passes:
        default = "check_unavailable"
    elif exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
        default = PROVIDER_ERROR
    return ModelRefusal(error_code_of(exc.headers) or default, str(exc.detail), passes=passes)


def _noting(costs: list[Decimal | None], text_bytes: int) -> Callable[[ModelPricing | None], Decimal]:
    def estimate(pricing: ModelPricing | None) -> Decimal:
        cost = estimate_cost(pricing, prompt_chars=text_bytes, max_output_tokens=None, default_output_tokens=0)
        priced = can_price(pricing, meter=EMBEDDINGS_BILLING.meter, reports_tokens=EMBEDDINGS_BILLING.reports_tokens)
        costs.append(cost if priced else None)
        return cost if priced else ZERO

    return estimate
