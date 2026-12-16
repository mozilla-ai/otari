"""How the vector store search route embeds its query: through the embeddings route's own scaffold.

The query is embedded by ``run_passthrough`` on the search request itself, as
the key's own ``/v1/embeddings`` call would be: the same billed user, rate
limit, model allowlist, country gate, pricing, budget reservation, usage row
and settlement, under the embeddings route's usage label. A refusal there
(a budget, a balance, a model the key may not use) is the search's answer.
The usage row records the model and tokens, never the query.
"""

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial

from any_llm.exceptions import AnyLLMError
from any_llm.types.completion import CreateEmbeddingResponse
from fastapi import HTTPException, Request, Response, status

from gateway.api.deps import PortSessionDep
from gateway.api.routes._passthrough import admit_passthrough, run_passthrough
from gateway.api.routes.embeddings import (
    USAGE_ENDPOINT,
    call_embedding_provider,
    embedding_estimate,
    refuse_non_embedding,
)
from gateway.core.config import GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.services.budgets import BudgetService
from gateway.services.inference import EMBEDDINGS_BILLING
from gateway.services.log_writer import LogWriter
from gateway.services.provider_kwargs import ResolvedProvider, resolve_provider_selector
from gateway.services.vector_stores import EmbeddedQuery, EmbeddingTargetMovedError, QueryEmbeddingUsage


class _TargetMoved(HTTPException):
    """An HTTPException, so ``run_passthrough`` gives the hold back as for any refusal made before the call."""

    def __init__(self) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "The embedding model moved.")


def _reached(resolved: ResolvedProvider) -> str:
    return f"{resolved.instance}:{resolved.model}"


class PassthroughQueryEmbedder:
    """Embeds a search query as the calling key's own embeddings request."""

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

    async def admit(self) -> None:
        await admit_passthrough(raw_request=self._raw_request, response=self._response, api_key=self._api_key)

    async def resolves(self, target: str) -> bool:
        try:
            resolved = resolve_provider_selector(
                self._config, target, self._api_key.user_id, workspace_id=self._api_key.workspace_id
            )
        except (ValueError, AnyLLMError):
            return False
        return _reached(resolved) == target

    async def embed_query(
        self, target: str, text: str, *, dimensions: int | None, before_sending: Callable[[], Awaitable[None]]
    ) -> EmbeddedQuery:
        inputs = [text]

        async def call(resolved: ResolvedProvider) -> CreateEmbeddingResponse:
            # The dispatch resolves the name again, so what it reached is checked where it is sent.
            if _reached(resolved) != target:
                raise _TargetMoved
            await before_sending()
            async with asyncio.timeout(self._config.provider_request_timeout_seconds):
                return await call_embedding_provider(resolved, selector=target, inputs=inputs, dimensions=dimensions)

        try:
            outcome = await run_passthrough(
                endpoint=USAGE_ENDPOINT,
                raw_request=self._raw_request,
                response=self._response,
                auth_result=(self._api_key, False),
                db=self._db,
                config=self._config,
                log_writer=self._log_writer,
                model=target,
                user=None,
                budgets=self._budgets,
                call_provider=call,
                refuse_model=partial(refuse_non_embedding, target),
                estimate=embedding_estimate(inputs),
                enforce_require_pricing=True,
                billing=EMBEDDINGS_BILLING,
                rate_limit_checked=True,
            )
        except _TargetMoved:
            raise EmbeddingTargetMovedError from None
        data = sorted(outcome.result.data, key=lambda item: item.index)
        usage = outcome.result.usage
        # An answer with no vector was still billed; the search reports an empty vector as an upstream failure.
        return EmbeddedQuery(
            vector=list(data[0].embedding) if data else [],
            usage=QueryEmbeddingUsage(
                model=target, prompt_tokens=usage.prompt_tokens if usage is not None else 0, cost_usd=outcome.cost
            ),
        )
