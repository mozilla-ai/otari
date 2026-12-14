"""How the vector store search route embeds its query: through the embeddings route's own scaffold.

The query is embedded by ``run_passthrough`` on the search request itself, as
the key's own ``/v1/embeddings`` call would be: the same billed user, rate
limit, model allowlist, country gate, pricing, budget reservation, usage row
and settlement, under the embeddings route's usage label. A refusal there
(a budget, a balance, a model the key may not use) is the search's answer.
The usage row records the model and tokens, never the query.
"""

from functools import partial

from fastapi import Request, Response

from gateway.api.deps import PortSessionDep
from gateway.api.routes._passthrough import run_passthrough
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
from gateway.services.vector_stores import EmbeddedQuery, QueryEmbeddingUsage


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

    async def embed_query(self, model: str, text: str) -> EmbeddedQuery:
        inputs = [text]
        outcome = await run_passthrough(
            endpoint=USAGE_ENDPOINT,
            raw_request=self._raw_request,
            response=self._response,
            auth_result=(self._api_key, False),
            db=self._db,
            config=self._config,
            log_writer=self._log_writer,
            model=model,
            user=None,
            budgets=self._budgets,
            call_provider=partial(call_embedding_provider, selector=model, inputs=inputs),
            refuse_model=partial(refuse_non_embedding, model),
            estimate=embedding_estimate(inputs),
            enforce_require_pricing=True,
            billing=EMBEDDINGS_BILLING,
        )
        data = sorted(outcome.result.data, key=lambda item: item.index)
        usage = outcome.result.usage
        # An answer with no vector was still billed; the search reports an empty vector as an upstream failure.
        return EmbeddedQuery(
            vector=list(data[0].embedding) if data else [],
            usage=QueryEmbeddingUsage(
                model=model, prompt_tokens=usage.prompt_tokens if usage is not None else 0, cost_usd=outcome.cost
            ),
        )
